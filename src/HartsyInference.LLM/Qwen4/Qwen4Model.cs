using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using HartsyInference.ModelAssets.Gguf.Codecs;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// Qwen4-35B-A3B text trunk on the engine's <see cref="IBackend"/>. Every projection and expert multiply runs through
/// <see cref="IBackend.Linear"/> on the weight as the checkpoint holds it: F32, or a quantized GGUF block format kept packed (CUDA only).
/// The gated residual read is host code over the host floats; its write, attention, the Gated DeltaNet conv and delta scan, and the norms
/// and activations go through the backend. The router's softmax and top-k are host code.
/// </summary>
public sealed partial class Qwen4Model : IDisposable
{
    private const string Prefix = "model.language_model.";

    /// <summary>The backend each decoder layer runs on: its stage's backend, one entry per layer.</summary>
    private readonly IBackend[] _layerBackends;

    /// <summary>The backend the final norm and lm_head run on: the last stage's.</summary>
    private readonly IBackend _outBackend;

    /// <summary>True when experts are released after each use (single device); false when a split holds them resident.</summary>
    private readonly bool _releaseExperts;

    private readonly Qwen4Config _cfg;

    /// <summary>The parsed checkpoint config.</summary>
    public Qwen4Config Config => _cfg;

    /// <summary>Host F32 values: norms, gated-residual parameters, the indexer, the PLE projections and the small GDN parameters.</summary>
    private readonly Dictionary<string, float[]> _w;

    /// <summary>The backend matrices, by trunk key (F32, or packed quantized on CUDA).</summary>
    private readonly Dictionary<string, Tensor> _m;

    /// <summary>For a GGUF checkpoint: grouped value head <c>g</c> is tiled index <c>_valueOrder[g]</c>. Null when the value heads are grouped.</summary>
    private readonly int[]? _valueOrder;

    private readonly Dictionary<int, Qwen4PleLayer> _ple;
    private readonly List<IDisposable> _owned;
    private readonly Dictionary<string, Tensor> _tensors = new(StringComparer.Ordinal);
    private readonly int _d, _n, _D, _r, _V;
    private bool _disposed;

    private Qwen4Model(LlmPlacement placement, Qwen4Weights loaded)
    {
        _cfg = loaded.Config;
        _layerBackends = new IBackend[_cfg.NumLayers];
        foreach (LlmStage stage in placement.Stages)
        {
            for (int i = stage.StartLayer; i < stage.EndLayer; i++) _layerBackends[i] = stage.Backend;
        }
        _outBackend = placement.LastBackend;
        _releaseExperts = placement.IsSingle;
        _w = loaded.Weights;
        _m = loaded.Matrices;
        _valueOrder = loaded.ValueHeadOrder;
        _ple = loaded.Ple;
        _owned = loaded.Owned;
        _d = _cfg.HiddenSize;
        _n = _cfg.HcCount;
        _D = _n * _d;
        _r = _cfg.HcLowRank;
        _V = _cfg.VocabSize;
    }

    /// <summary>Loads a Qwen4 checkpoint directory onto <paramref name="backend"/>.</summary>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (only the CPU and CUDA backends do; Vulkan is not built).</exception>
    /// <param name="adjust">Optional change to the parsed config, for negative controls that flip one formula; production callers pass null.</param>
    public static Qwen4Model Load(string dir, IBackend backend, Func<Qwen4Config, Qwen4Config>? adjust = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        RequireQwen4Backend(backend);
        return FromWeights(backend, Qwen4ReferenceModel.LoadWeights(dir, adjust));
    }

    /// <summary>Loads a Qwen4 checkpoint directory across the stages of <paramref name="placement"/>: each stage's decoder layers run on
    /// its backend, and the final norm and lm_head run on the last stage's. Every stage backend must be a Qwen4 backend.</summary>
    /// <exception cref="ArgumentException">The placement does not cover exactly the checkpoint's layers.</exception>
    /// <exception cref="NotSupportedException">A stage's backend has no Qwen4 path, or a CPU stage would multiply a packed quantized weight.</exception>
    public static Qwen4Model Load(string dir, LlmPlacement placement, Func<Qwen4Config, Qwen4Config>? adjust = null)
    {
        ArgumentNullException.ThrowIfNull(placement);
        foreach (LlmStage stage in placement.Stages) RequireQwen4Backend(stage.Backend);
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(dir, adjust);
        try
        {
            return FromWeights(placement, loaded);
        }
        catch
        {
            foreach (IDisposable d in loaded.Owned) d.Dispose();
            throw;
        }
    }

    /// <summary>Refuses a backend with no Qwen4 path by name. The CPU and CUDA backends have one; any other backend is refused before it runs an op.</summary>
    internal static void RequireQwen4Backend(IBackend backend)
    {
        if (backend is CpuBackend || backend.Device.IsCuda) return;
        throw new NotSupportedException($"Qwen4Model runs on the CPU and CUDA backends only; {backend.GetType().Name} has no Qwen4 path yet.");
    }

    /// <summary>The CPU engine multiplies F32 matrices only: a packed matrix that this stage's layers, or lm_head on the last stage, would
    /// multiply is refused by name.</summary>
    private static void RequireF32ForCpu(LlmStage stage, IBackend lastBackend, Qwen4Weights loaded)
    {
        bool last = ReferenceEquals(stage.Backend, lastBackend);
        foreach (KeyValuePair<string, Tensor> kv in loaded.Matrices)
        {
            if (!kv.Value.DType.IsQuantized) continue;
            int layer = LayerOf(kv.Key);
            bool mine = kv.Key == "lm_head.weight" ? last : layer >= stage.StartLayer && layer < stage.EndLayer;
            if (mine)
            {
                throw new NotSupportedException($"Qwen4Model on the CPU backend (layers [{stage.StartLayer},{stage.EndLayer})) reads F32 "
                    + $"matrices; '{kv.Key}' is {kv.Value.DType}, a packed quantized weight, which only the CUDA backend multiplies.");
            }
        }
    }

    /// <summary>The decoder layer a trunk key belongs to, or -1 for a key outside the layer stack.</summary>
    private static int LayerOf(string key)
    {
        string head = Prefix + "layers.";
        if (!key.StartsWith(head, StringComparison.Ordinal)) return -1;
        int end = key.IndexOf('.', head.Length);
        return end > head.Length && int.TryParse(key.AsSpan(head.Length, end - head.Length), out int layer) ? layer : -1;
    }

    /// <summary>The backend decoder layer <paramref name="layer"/> runs on.</summary>
    internal IBackend LayerBackend(int layer) => _layerBackends[layer];

    /// <summary>Builds the trunk from already-read weights (the safetensors reader or <see cref="Qwen4GgufWeights"/>), taking ownership of them.</summary>
    /// <exception cref="NotSupportedException">The CPU backend was asked to multiply a quantized matrix: only the CUDA backend keeps quantized weights packed.</exception>
    internal static Qwen4Model FromWeights(IBackend backend, Qwen4Weights loaded)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(loaded);
        return FromWeights(LlmPlacement.Single(backend, loaded.Config.NumLayers), loaded);
    }

    /// <summary>Builds the trunk across the stages of <paramref name="placement"/>, taking ownership of <paramref name="loaded"/>. A placement
    /// the trunk cannot run is refused before any weight is uploaded; on a refusal the weights stay with the caller to dispose.</summary>
    /// <exception cref="ArgumentException">The placement does not cover exactly the checkpoint's layers.</exception>
    /// <exception cref="NotSupportedException">A stage's backend has no Qwen4 path, or a CPU stage would multiply a packed quantized weight.</exception>
    internal static Qwen4Model FromWeights(LlmPlacement placement, Qwen4Weights loaded)
    {
        ArgumentNullException.ThrowIfNull(placement);
        ArgumentNullException.ThrowIfNull(loaded);
        if (placement.LayerCount != loaded.Config.NumLayers)
        {
            throw new ArgumentException(
                $"The placement covers {placement.LayerCount} layers; the checkpoint has {loaded.Config.NumLayers}.", nameof(placement));
        }
        foreach (LlmStage stage in placement.Stages)
        {
            RequireQwen4Backend(stage.Backend);
            if (stage.Backend is CpuBackend) RequireF32ForCpu(stage, placement.LastBackend, loaded);
        }
        Qwen4Model model = new(placement, loaded);
        try
        {
            model.BuildBackendParameters();
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Runs the trunk over <paramref name="ids"/> and returns the logits, <c>[seq, vocab]</c> row-major.</summary>
    public float[] Logits(int[] ids) => Run(ids, null);

    /// <summary>Runs the trunk and returns the residual stream after each decoder layer, <c>[seq, hc * hidden]</c> each.</summary>
    public float[][] Streams(int[] ids)
    {
        List<float[]> streams = [];
        Run(ids, streams);
        return [.. streams];
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor t in _tensors.Values) t.Dispose();
        _tensors.Clear();
        foreach (IDisposable d in _owned) d.Dispose();
        _owned.Clear();
    }

    /// <summary>Parameters the backend reads as tensors. The Qwen4 norms apply <c>1 + w</c>, folded here once so
    /// <see cref="IBackend.RmsNorm"/> computes the same product; the DeltaNet decay is <c>-exp(A_log)</c>.</summary>
    private void BuildBackendParameters()
    {
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            if (_cfg.IsLinear(i))
            {
                string la = p + "linear_attn.";
                _tensors[la + "conv1d.weight"] = HostMath.Tensor(_w[la + "conv1d.weight"], ConvDim(), _cfg.LinearConvKernel);
                _tensors[la + "dt_bias"] = HostMath.Tensor(_w[la + "dt_bias"], _cfg.LinearNumValueHeads);
                float[] decay = new float[_cfg.LinearNumValueHeads];
                float[] aLog = _w[la + "A_log"];
                for (int h = 0; h < decay.Length; h++) decay[h] = -MathF.Exp(aLog[h]);
                _tensors[la + "neg_exp_A"] = HostMath.Tensor(decay, decay.Length);
                _tensors[la + "norm.weight"] = HostMath.Tensor(_w[la + "norm.weight"], _cfg.LinearValueHeadDim);
            }
            else
            {
                string sa = p + "self_attn.";
                _tensors[sa + "q_norm.weight"] = Folded(_w[sa + "q_norm.weight"], _cfg.HeadDim);
                _tensors[sa + "k_norm.weight"] = Folded(_w[sa + "k_norm.weight"], _cfg.HeadDim);
            }
        }
    }

    private int ConvDim() => 2 * _cfg.LinearNumKeyHeads * _cfg.LinearKeyHeadDim + _cfg.LinearNumValueHeads * _cfg.LinearValueHeadDim;

    private static Tensor Folded(float[] w, int dim)
    {
        float[] one = new float[dim];
        for (int c = 0; c < dim; c++) one[c] = 1f + w[c];
        return HostMath.Tensor(one, dim);
    }

    private float[] Run(int[] ids, List<float[]>? streams) => Project(Hidden(ids, streams), ids.Length);

    /// <summary>The final hidden rows after the output mixer, <c>[seq, hidden]</c> row-major, before <c>lm_head</c>. Full recompute over <paramref name="ids"/>.</summary>
    public float[] Hidden(int[] ids) => Hidden(ids, null);

    /// <summary><c>lm_head</c> over <paramref name="rows"/> hidden rows, <c>[rows, vocab]</c> row-major.</summary>
    public float[] Project(float[] hidden, int rows)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Lin(_outBackend, hidden, rows, _d, _V, "lm_head.weight");
    }

    /// <summary>A projection <c>y = x Wᵀ</c> on <paramref name="backend"/>: <paramref name="x"/> is <c>[rows, inDim]</c> host F32, the result
    /// <c>[rows, outDim]</c>. The weight is the matrix <paramref name="key"/> of the checkpoint, as held (packed or F32).</summary>
    private float[] Lin(IBackend backend, ReadOnlySpan<float> x, int rows, int inDim, int outDim, string key)
    {
        Tensor weight = _m[key];
        using Tensor xT = HostMath.Tensor(x, rows, inDim);
        using Tensor yT = new(new TensorShape(rows, outDim), DType.F32);
        backend.Linear(yT, xT, weight, null);
        return yT.AsReadOnlySpan<float>().ToArray();
    }

    private float[] Hidden(int[] ids, List<float[]>? streams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Length == 0) throw new ArgumentException("The sequence is empty.", nameof(ids));
        int T = ids.Length;
        float[] x = Embed(ids, T);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            IBackend be = _layerBackends[i];
            if (_ple.TryGetValue(i, out Qwen4PleLayer? ple))
            {
                float[] delta = ple.Forward(x, ids);
                for (int e = 0; e < x.Length; e++) x[e] += delta[e];
            }
            string p = Prefix + $"layers.{i}.";

            // Attention (or Gated DeltaNet) behind the attention gated residual.
            float[] attnIn = new float[T * _d], attnInject = new float[T * _n];
            ReadGatedResidual(x, T, p + "attn_hyper_connection.", attnIn, attnInject);
            float[] sub = _cfg.IsLinear(i) ? DeltaNetLayer(attnIn, T, i) : AttentionLayer(attnIn, T, i);
            x = Mix(be, x, attnInject, sub, T);

            // MoE behind the MLP gated residual.
            float[] mlpIn = new float[T * _d], mlpInject = new float[T * _n];
            ReadGatedResidual(x, T, p + "mlp_hyper_connection.", mlpIn, mlpInject);
            float[] ffn = MoeLayer(mlpIn, T, i);
            x = Mix(be, x, mlpInject, ffn, T);

            streams?.Add((float[])x.Clone());
        }

        float[] final = new float[T * _d];
        ReadGatedResidual(x, T, Prefix + "hyper_connection_mixer.", final, null);
        return final;
    }

    /// <summary>The residual stream of every token: the embedding row, replicated into each of the <c>n</c> groups. A quantized table is
    /// decoded one row at a time by its codec (rows are whole blocks), so the table is never widened.</summary>
    private float[] Embed(int[] ids, int T)
    {
        Tensor table = _m[Prefix + "embed_tokens.weight"];
        float[] x = new float[T * _D];
        float[] row = new float[_d];
        for (int t = 0; t < T; t++)
        {
            int id = ids[t];
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
            EmbedRow(table, id, row);
            for (int g = 0; g < _n; g++) Array.Copy(row, 0, x, t * _D + g * _d, _d);
        }
        return x;
    }

    /// <summary>Row <paramref name="id"/> of the embedding table as F32: a copy of an F32 row, or the codec's decode of its block bytes.</summary>
    private static unsafe void EmbedRow(Tensor table, int id, float[] dst)
    {
        if (table.DType == DType.F32)
        {
            table.AsReadOnlySpan<float>().Slice(id * dst.Length, dst.Length).CopyTo(dst);
            return;
        }
        if (!table.DType.IsQuantized || !GgufCodecRegistry.Supports(table.DType))
            throw new NotSupportedException($"The Qwen4 embedding table is {table.DType}; the trunk has no row decode for it.");
        long rowBytes = (long)dst.Length / table.DType.BlockElementCount * table.DType.BlockByteSize;
        fixed (float* p = dst) GgufCodecRegistry.Get(table.DType).DequantizeToF32((byte*)table.DataPointer + id * rowBytes, p, dst.Length);
    }

    /// <summary>The gated residual read side for every row: the sublayer input and, with <paramref name="inject"/>, the write weights.</summary>
    private void ReadGatedResidual(float[] x, int T, string hc, float[] mixed, float[]? inject)
    {
        float[] hcNorm = _w[hc + "hc_norm.weight"], down = _w[hc + "input_mix_weight_down.weight"], up = _w[hc + "input_mix_weight_up.weight"];
        float[] injectWeight = inject is null ? [] : _w[hc + "block_inject_weight.weight"];
        float[] scratch = new float[GatedResidualHost.ScratchLength(_n, _d, _r)];
        for (int t = 0; t < T; t++)
        {
            GatedResidualHost.Read(x.AsSpan(t * _D, _D), _n, _d, _r, _cfg.RmsNormEps, hcNorm, down, up, injectWeight,
                mixed.AsSpan(t * _d, _d), inject is null ? Span<float>.Empty : inject.AsSpan(t * _n, _n), scratch);
        }
    }

    /// <summary>The gated residual's write side, <c>out[g] = x[g] + inject[g] * sub</c>, as the backend's HcPostMix with an identity comb.</summary>
    private float[] Mix(IBackend backend, float[] residual, float[] inject, float[] sub, int T)
    {
        float[] identity = new float[T * _n * _n];
        for (int t = 0; t < T; t++)
            for (int g = 0; g < _n; g++) identity[(t * _n + g) * _n + g] = 1f;
        using Tensor resT = HostMath.Tensor(residual, T, _n, _d);
        using Tensor subT = HostMath.Tensor(sub, T, _d);
        using Tensor postT = HostMath.Tensor(inject, T, _n);
        using Tensor combT = HostMath.Tensor(identity, T, _n, _n);
        using Tensor outT = new(new TensorShape(T, _n, _d), DType.F32);
        backend.HcPostMix(outT, subT, resT, postT, combT);
        return outT.AsReadOnlySpan<float>().ToArray();
    }
}
