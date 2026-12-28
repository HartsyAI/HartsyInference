using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

/// <summary>Validate uniform reductions and gathers before either transport allocates or copies a buffer.</summary>
internal static class CollectiveLayout
{
    internal static long ValidateGather(IReadOnlyList<Tensor> sendBuffers, IReadOnlyList<Tensor> recvBuffers, int ranks)
    {
        long count = ValidateUniform(sendBuffers, ranks, nameof(sendBuffers));
        long recvCount = ValidateUniform(recvBuffers, ranks, nameof(recvBuffers));
        if (recvCount != checked(count * ranks) || recvBuffers[0].DType != sendBuffers[0].DType)
        {
            throw new ArgumentException($"AllGather requires {count}×{ranks} {sendBuffers[0].DType} elements per receiver.", nameof(recvBuffers));
        }
        return checked(count * sendBuffers[0].DType.SizeInBytes);
    }

    internal static long ValidateUniform(IReadOnlyList<Tensor> tensors, int ranks, string name)
    {
        if (tensors.Count != ranks)
        {
            throw new ArgumentException($"Expected one tensor per rank ({ranks}), got {tensors.Count}.", name);
        }
        long count = tensors[0].ElementCount;
        DType dtype = tensors[0].DType;
        if (dtype.SizeInBytes == 0)
        {
            throw new ArgumentException($"Collectives over block-quantized dtype {dtype} are not supported.", name);
        }
        foreach (Tensor t in tensors)
        {
            if (t.ElementCount != count || t.DType != dtype)
            {
                throw new ArgumentException($"Expected {count}×{dtype}, got {t.ElementCount}×{t.DType}.", name);
            }
        }
        return count;
    }
}
