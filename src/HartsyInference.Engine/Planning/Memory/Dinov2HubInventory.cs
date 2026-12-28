using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Standalone ViT-L/14 with registers in the torch.hub layout used by SAM 3D.</summary>
internal static class Dinov2HubInventory
{
    private static readonly IReadOnlyDictionary<string, TensorShape> Required = Dinov2HubKeys.Layout(Dinov2Preset.LargeReg).Hub;

    /// <summary>Borrowed F32 payload. Each fused QKV source backs three views and is counted once.</summary>
    internal static long Validate(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        ArgumentNullException.ThrowIfNull(descriptors);
        long mapped = 0;
        foreach ((string name, SafeTensorDescriptor source) in descriptors)
        {
            if (source.Name != name)
                throw new InvalidDataException($"DINOv2 hub descriptor '{name}' has a mismatched name.");
            if (source.DType != DType.F32)
                throw new NotSupportedException($"Standalone DINOv2 hub requires F32 weights. '{name}' is {source.DType}.");
            if (source.ByteLength != Tensor.ComputeByteSize(source.Shape, source.DType))
                throw new InvalidDataException($"DINOv2 hub tensor '{name}' has an invalid byte length.");
            if (name == "mask_token") continue;
            if (!Required.TryGetValue(name, out TensorShape expected))
                throw new NotSupportedException($"Unexpected standalone DINOv2 hub tensor '{name}'.");
            if (source.Shape != expected)
                throw new InvalidDataException($"DINOv2 hub tensor '{name}' has shape {source.Shape}, expected {expected}.");
            mapped = checked(mapped + source.ByteLength);
        }
        foreach (string name in Required.Keys)
            if (!descriptors.ContainsKey(name))
                throw new InvalidDataException($"DINOv2 hub tensor '{name}' is missing.");
        return mapped;
    }
}
