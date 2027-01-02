using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Inkling's sigmoid router and capped SiTU experts. Each pass reads only the experts its tokens selected.</summary>
internal sealed class Inkling2Moe : IDisposable
{
    private readonly MoeFeedForward _moe;
    private readonly int _hidden;
    private readonly List<Tensor> _owned = [];
    private readonly CpuBackend _host = new();

    /// <summary>Borrows the row-major banks, router and selection bias of one physical layer.</summary>
    internal Inkling2Moe(int layer, Inkling2Config config, IReadOnlyDictionary<string, Tensor> weights)
    {
        _hidden = config.HiddenSize;
        int experts = config.ExpertCount, inner = config.ExpertSize;
        string prefix = $"blk.{layer}";
        string native = $"model.llm.layers.{layer}.mlp.experts.";
        bool hf = weights.ContainsKey(native + "w13_weight");
        MoeConfig moe = new()
        {
            NumExperts = experts, NumExpertsPerTok = config.ExpertsUsed, MoeIntermediateSize = inner,
            Scoring = MoeScoring.Sigmoid, NormTopKProb = true, RoutedScalingFactor = config.RouteScale,
            Activation = ActivationKind.Situ, ActivationSituBeta = config.GateCap, ActivationSituLinearBeta = config.UpCap,
        };
        _moe = new MoeFeedForward(moe, _hidden, lowVram: false);
        try
        {
            Dictionary<string, Tensor> router = new()
            {
                [prefix + ".mlp.gate.weight"] = RouterF32(Inkling2Ops.Weight(weights, prefix + ".ffn_gate_inp.weight", experts, _hidden)),
            };
            if (weights.TryGetValue(prefix + ".exp_probs_b.bias", out Tensor? bias))
                router[prefix + ".mlp.gate.e_score_correction_bias"] = RouterF32(bias);

            ExpertBank gateUp = new(weights, hf ? native + "w13_weight" : prefix + ".ffn_gate_up_exps", hf,
                experts, checked(2 * inner), _hidden, _owned, _host);
            ExpertBank down = new(weights, hf ? native + "w2_weight" : prefix + ".ffn_down_exps", hf,
                experts, _hidden, inner, _owned, _host);
            _moe.LoadStreamedExperts(router, prefix, gateUp.Read, down.Read);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Returns an owned [tokens, hidden] matrix for normalized rows.</summary>
    internal Tensor Forward(IBackend backend, Tensor x)
    {
        ObjectDisposedException.ThrowIf(_owned.Count == 0, this);
        if (x.DType != DType.F32 || x.Shape.Rank != 2 || x.Shape[1] != _hidden || x.Shape[0] < 1)
            throw new ArgumentException($"Expected F32 [tokens, {_hidden}].", nameof(x));
        int rows = checked((int)x.Shape[0]);
        using Tensor batch = x.Reshape(new TensorShape(1, rows, _hidden));
        // The router and every selected expert read the same batch. Upload it once per visit.
        using Tensor? resident = backend.Device.IsCuda ? ProjectionOps.MakeResident(backend, batch) : null;
        return _moe.Forward(backend, resident ?? batch, rows).IntoShape(x.Shape);
    }

    private Tensor RouterF32(Tensor original)
    {
        Tensor result = ProjectionOps.EnsureF32(original);
        if (!ReferenceEquals(result, original)) _owned.Add(result);
        return result;
    }

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _owned.Clear();
        _host.Dispose();
    }

    private sealed class ExpertBank
    {
        private readonly Tensor _flat;
        private readonly Tensor[] _views = [];
        private readonly Tensor? _outerScale;
        private readonly QuantRecipe? _recipe;
        private readonly bool _interleaved;
        private readonly int _rows;
        private readonly int _cols;
        private readonly CpuBackend _host;

        internal ExpertBank(IReadOnlyDictionary<string, Tensor> weights, string key, bool hf, int experts,
            int rows, int cols, List<Tensor> owned, CpuBackend host)
        {
            _host = host;
            _rows = rows;
            _cols = cols;
            _interleaved = hf && key.EndsWith(".w13_weight", StringComparison.Ordinal);
            string name = hf ? key : key + ".weight";
            if (!weights.TryGetValue(name, out Tensor? bank)) throw new InvalidDataException($"Missing Inkling 2 expert bank '{name}'.");
            bool nv = hf && bank.DType == DType.U8;
            bool mx = bank.DType == DType.F8E4M3;
            int storedCols = nv ? cols / 2 : cols;
            long totalRows = checked((long)experts * rows);
            if (bank.Shape != new TensorShape(experts, rows, storedCols) || cols % bank.DType.BlockElementCount != 0)
                throw new InvalidDataException($"Invalid expert bank '{name}' {bank.Shape} for {experts} matrices of [{rows}, {cols}].");
            _flat = bank.Reshape(new TensorShape(totalRows, storedCols));
            owned.Add(_flat);

            if (!hf && weights.TryGetValue(key + ".scale", out Tensor? scales))
            {
                ValidateScales(scales, experts, key);
                _outerScale = scales;
            }
            if (nv)
            {
                Tensor amax = Inkling2Ops.Weight(weights, key + "_amax", experts);
                Tensor denominator = Inkling2Ops.Weight(weights, key + "_outer_scale_denominator", 1);
                ValidateScales(amax, experts, key);
                float divisor = denominator.DType == DType.F32 ? denominator.AsReadOnlySpan<float>()[0] : float.NaN;
                if (!float.IsFinite(divisor) || divisor <= 0)
                    throw new InvalidDataException($"Invalid outer scale denominator for '{key}'.");
                _outerScale = new Tensor(new TensorShape(experts), DType.F32);
                owned.Add(_outerScale);
                for (int i = 0; i < experts; i++) _outerScale.AsSpan<float>()[i] = amax.AsReadOnlySpan<float>()[i] / divisor;
                ValidateScales(_outerScale, experts, key);
            }
            if (mx || nv)
            {
                string scaleName = key + (hf ? "_scale" : ".mx_scale");
                int block = nv ? 16 : 32;
                DType scaleType = nv ? DType.F8E4M3 : DType.U8;
                if (!weights.TryGetValue(scaleName, out Tensor? grid) || grid.DType != (hf ? scaleType : DType.I8)
                    || cols % block != 0 || grid.Shape != new TensorShape(experts, rows, cols / block))
                    throw new InvalidDataException($"Expected one '{scaleName}' multiplier per {block} inputs.");
                Tensor flatGrid = grid.ReinterpretAs(scaleType, new TensorShape(totalRows, cols / block));
                owned.Add(flatGrid);
                _recipe = new QuantRecipe
                {
                    Encoding = nv ? QuantEncoding.Nvfp4 : QuantEncoding.Fp8E4M3BlockE8M0,
                    Geometry = new BlockGeometry(1, block), ScaleDType = scaleType, Scale = flatGrid,
                    LogicalRows = totalRows, LogicalCols = cols,
                };
            }
            else if (bank.DType != DType.F32 && bank.DType != DType.F16 && bank.DType != DType.BF16
                && (hf || !GgufCodecRegistry.Supports(bank.DType)))
                throw new NotSupportedException($"Unsupported '{name}' dtype {bank.DType.Name}.");

            if (_recipe is null && !_interleaved)
            {
                // Stable zero-copy views let the backend retain hot experts under its own residency budget.
                _views = new Tensor[experts];
                for (int i = 0; i < experts; i++)
                {
                    _views[i] = _flat.SliceRows((long)i * rows, rows);
                    owned.Add(_views[i]);
                }
            }
        }

        private static void ValidateScales(Tensor tensor, int experts, string key)
        {
            if (tensor.DType != DType.F32 || tensor.Shape != new TensorShape(experts))
                throw new InvalidDataException($"'{key}' needs one F32 scale per expert.");
            foreach (float scale in tensor.AsReadOnlySpan<float>())
                if (scale < 0 || !float.IsFinite(scale)) throw new InvalidDataException($"Invalid outer scale for '{key}'.");
        }

        /// <summary>Returns one expert matrix. Only supported GGUF formats stay packed through the device projection.</summary>
        internal MoeFeedForward.StreamedProjection Read(IBackend backend, int expert)
        {
            long offset = (long)expert * _rows;
            float factor = _outerScale?.AsReadOnlySpan<float>()[expert] ?? 1f;
            // A non-unit outer scale must round into the weights before the CPU dot product.
            if (backend is CpuBackend && _views.Length > 0 && _flat.DType == DType.IQ4_NL && factor == 1f && Inkling2Iq4Nl.Supported)
                return new MoeFeedForward.StreamedProjection(_views[expert], Borrowed: true, Project: Inkling2Iq4Nl.Project);
            if (_views.Length > 0 && (!_flat.DType.IsQuantized || backend.SupportsResidentQuant(_views[expert])))
                return new MoeFeedForward.StreamedProjection(_views[expert], factor, Borrowed: true);

            Tensor result = new(new TensorShape(_rows, _cols), DType.F32);
            try
            {
                using Tensor? temporary = _interleaved ? new Tensor(result.Shape, DType.F32) : null;
                Tensor target = temporary ?? result;
                if (_recipe?.Encoding == QuantEncoding.Nvfp4)
                {
                    using Tensor scalar = _outerScale!.SliceRows(expert, 1);
                    ModelOptNvfp4Codec.DequantRows(_flat.AsReadOnlySpan<byte>(), _recipe with { GlobalScale = scalar },
                        offset, _rows, target.AsSpan<float>());
                    factor = 1f;
                }
                else if (_recipe is not null)
                    Fp8BlockE8M0Codec.DequantRows(_flat.AsReadOnlySpan<byte>(), _recipe, offset, _rows, target.AsSpan<float>());
                else if (_flat.DType.IsQuantized)
                    DecodeGguf(offset, target);
                else
                    WeightDequantizer.ToF32Rows(_flat, null, offset, _rows, target.AsSpan<float>());
                if (factor != 1f) StackedExperts.ScaleExperts(target, [factor], 1);
                if (temporary is not null)
                {
                    // The release stores [gate0,up0,gate1,up1,...] where GGUF concatenates the two projections.
                    _host.Permute0213(result, temporary, _rows / 2, 2, _cols);
                }
                return new MoeFeedForward.StreamedProjection(result);
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        private unsafe void DecodeGguf(long offset, Tensor target)
        {
            IGgufCodec codec = GgufCodecRegistry.Get(_flat.DType);
            long stride = _flat.DType.ComputeByteCount(_cols);
            nint src = (nint)_flat.DataPointer + checked((nint)(offset * stride));
            nint dst = (nint)target.DataPointer;
            CpuParallel.ForRanges(_rows, 32, _cols, (codec, stride, src, dst, cols: _cols), static (first, count, state) =>
                state.codec.DequantizeToF32((byte*)state.src + first * state.stride, (float*)state.dst + first * state.cols,
                    count * state.cols));
        }
    }
}
