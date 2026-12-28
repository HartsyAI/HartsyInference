using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>Maps the GLM loop text weights. The CPU backend widens a routed expert's scale grid only when it runs.</summary>
internal sealed class GlmLoopCheckpoint : IModelWeightSource, IDisposable
{
    private readonly ShardedSafeTensorSet _shards;
    private readonly IReadOnlyDictionary<string, QuantBinding> _bindings;
    private readonly Dictionary<string, Tensor> _scales = new(StringComparer.Ordinal);

    public GlmLoopCheckpoint(string directory)
        : this(OpenShards(directory))
    {
    }

    private static ShardedSafeTensorSet OpenShards(string directory)
    {
        ShardSetOptions options = new() { AdviseRandom = true };
        return File.Exists(Path.Combine(directory, "model.safetensors.index.json"))
            ? ShardedSafeTensorSet.OpenIndex(directory, options)
            : ShardedSafeTensorSet.OpenFiles([Path.Combine(directory, "model.safetensors")], options);
    }

    internal GlmLoopCheckpoint(ShardedSafeTensorSet shards)
    {
        _shards = shards;
        try
        {
            Dictionary<string, TensorLocation> text = _shards.Inventory.Where(pair => IsText(pair.Key))
                .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
            _bindings = QuantCompanionBinder.Bind(text, QuantFlavor.Official).Bindings;
            foreach ((string name, QuantBinding binding) in _bindings)
                if (binding.Encoding != QuantEncoding.Fp8E4M3BlockE8M0 || binding.Geometry != new BlockGeometry(1, 32)
                    || binding.ScaleKey != name + "_scale_inv" || binding.LogicalCols % 32 != 0)
                    throw new InvalidDataException($"Expected row-major MXFP8 1x32 blocks for {name}.");
        }
        catch
        {
            _shards.Dispose();
            throw;
        }
    }

    private static bool IsText(string name) => name.StartsWith("model.language_model.", StringComparison.Ordinal)
        || name.StartsWith("loop_region_gate_1_", StringComparison.Ordinal) || name.StartsWith("lm_head.", StringComparison.Ordinal);

    public IEnumerable<string> Names => _shards.Inventory.Keys.Where(name => IsText(name) && !name.EndsWith("_scale_inv", StringComparison.Ordinal));

    public Tensor Read(string name)
    {
        Tensor tensor = _shards.GetTensor(name);
        try
        {
            if (!_bindings.TryGetValue(name, out QuantBinding? binding))
            {
                if (tensor.DType != DType.F32 && tensor.DType != DType.BF16 && tensor.DType != DType.F16)
                    throw new InvalidDataException($"GLM loop requires float or MXFP8 weights. Got {tensor.DType} for {name}.");
                if (name == "model.language_model.embed_tokens.weight" && tensor.DType == DType.F16)
                {
                    Tensor wide = tensor.CastTo(DType.F32);
                    tensor.Dispose();
                    return wide;
                }
                return tensor;
            }

            QuantWeightInfo info = binding.ToWeightInfo(Scale);
            // MLA folds this projection into per-head F32 matrices once. Its projection helper cannot consume
            // a raw MXFP8 matrix, and folding the raw bytes without the block multipliers changes the keys.
            if (name.EndsWith(".kv_b_proj.weight", StringComparison.Ordinal))
            {
                Tensor dense = new(tensor.Shape, DType.F32);
                try
                {
                    WeightDequantizer.ToF32Rows(tensor, info, 0, tensor.Shape[0], dense.AsSpan<float>());
                }
                catch
                {
                    dense.Dispose();
                    throw;
                }
                tensor.Dispose();
                return dense;
            }
            if (name == "model.language_model.embed_tokens.weight" || name.EndsWith(".mlp.gate.weight", StringComparison.Ordinal)
                || name.StartsWith("loop_region_gate_", StringComparison.Ordinal))
                throw new InvalidDataException($"GLM loop requires the original floating-point {name}.");
            tensor.QuantInfo = info with { Format = Fp8BlockDispatch.RowMajorMxfp8 };
            return tensor;
        }
        catch
        {
            tensor.Dispose();
            throw;
        }
    }

    private Tensor Scale(string name)
    {
        if (!_scales.TryGetValue(name, out Tensor? scale))
        {
            scale = _shards.GetTensor(name);
            _scales.Add(name, scale);
        }
        return scale;
    }

    public void Dispose()
    {
        foreach (Tensor scale in _scales.Values) scale.Dispose();
        _scales.Clear();
        _shards.Dispose();
    }
}
