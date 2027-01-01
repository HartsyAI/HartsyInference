using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.ThreeD.Models.UniRig;

/// <summary>
/// UniRig Lightning and safetensors checkpoints keyed by module path. Dispose after the modules built from them.
/// </summary>
public sealed class UniRigCheckpoint : IDisposable
{
    private const string EnvelopePrefix = "state_dict.model.";
    private const string ComfyPrefix = "model.";

    private readonly AnyFormatCheckpointLoader? _loader;

    private UniRigCheckpoint(AnyFormatCheckpointLoader? loader, IReadOnlyDictionary<string, Tensor> tensors)
    {
        _loader = loader;
        Tensors = tensors;
    }

    /// <summary>Tensors by upstream module path, e.g. <c>mesh_encoder.encoder.input_proj.weight</c>.</summary>
    public IReadOnlyDictionary<string, Tensor> Tensors { get; }

    /// <summary>Read F32 weights under the Lightning or ComfyUI prefix, skipping BatchNorm counters.</summary>
    public static UniRigCheckpoint Load(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        AnyFormatCheckpointLoader loader = new();
        try
        {
            loader.Load(RepackedCheckpoint.Resolve(path), recursiveFlatten: true);
            Dictionary<string, Tensor> raw = loader.GetAllTensors();
            Dictionary<string, Tensor> tensors = new(raw.Count, StringComparer.Ordinal);
            foreach (KeyValuePair<string, Tensor> pair in raw)
            {
                int prefix = pair.Key.StartsWith(EnvelopePrefix, StringComparison.Ordinal) ? EnvelopePrefix.Length
                    : loader.WasSafeTensors && pair.Key.StartsWith(ComfyPrefix, StringComparison.Ordinal) ? ComfyPrefix.Length : 0;
                if (prefix == 0 || pair.Key.EndsWith(".num_batches_tracked", StringComparison.Ordinal))
                {
                    continue;
                }

                if (pair.Value.DType != DType.F32)
                {
                    throw new HartsyInferenceException($"UniRig checkpoint tensor '{pair.Key}' is {pair.Value.DType.Name}; only F32 is supported.");
                }

                if (!tensors.TryAdd(pair.Key[prefix..], pair.Value))
                    throw new HartsyInferenceException($"Duplicate UniRig weight '{pair.Key[prefix..]}' across checkpoint prefixes.");
            }

            if (tensors.Count == 0)
            {
                throw new HartsyInferenceException($"'{path}' holds no UniRig weights under '{EnvelopePrefix}' or '{ComfyPrefix}'.");
            }

            return new UniRigCheckpoint(loader, tensors);
        }
        catch
        {
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Wraps tensors already in memory (keyed by module path); the caller keeps ownership of them.</summary>
    public static UniRigCheckpoint FromTensors(IReadOnlyDictionary<string, Tensor> tensors)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        return new UniRigCheckpoint(null, tensors);
    }

    /// <summary>Returns the named tensor after checking its exact shape.</summary>
    public Tensor Get(string name, params long[] shape) => Get(Tensors, name, shape);

    /// <summary>Returns the named tensor of <paramref name="tensors"/> after checking its exact shape.</summary>
    public static Tensor Get(IReadOnlyDictionary<string, Tensor> tensors, string name, params long[] shape)
    {
        if (!tensors.TryGetValue(name, out Tensor? tensor))
        {
            throw new HartsyInferenceException($"UniRig weight '{name}' is missing.");
        }

        TensorShape expected = new(shape);
        return tensor.Shape.Equals(expected)
            ? tensor
            : throw new HartsyInferenceException($"UniRig weight '{name}' has shape {tensor.Shape}, expected {expected}.");
    }

    public void Dispose() => _loader?.Dispose();
}
