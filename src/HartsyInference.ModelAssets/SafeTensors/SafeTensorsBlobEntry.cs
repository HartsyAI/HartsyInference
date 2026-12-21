using System.Runtime.InteropServices;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>One array to put into a safetensors blob: a name, its element type and shape, and the little-endian bytes.</summary>
public readonly record struct SafeTensorsBlobEntry(string Name, DType DType, long[] Shape, ReadOnlyMemory<byte> Data)
{
    /// <summary>An I32 array.</summary>
    public static SafeTensorsBlobEntry FromInts(string name, ReadOnlySpan<int> values, params long[] shape)
        => Make(name, DType.I32, MemoryMarshal.AsBytes(values), shape, sizeof(int));

    /// <summary>An F32 array.</summary>
    public static SafeTensorsBlobEntry FromFloats(string name, ReadOnlySpan<float> values, params long[] shape)
        => Make(name, DType.F32, MemoryMarshal.AsBytes(values), shape, sizeof(float));

    private static SafeTensorsBlobEntry Make(string name, DType dtype, ReadOnlySpan<byte> bytes, long[] shape, int width)
    {
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Blob arrays are written little-endian from the machine's own layout.");
        long elements = 1;
        foreach (long dim in shape) elements = checked(elements * dim);
        if (elements * width != bytes.Length)
            throw new ArgumentException($"Array '{name}' holds {bytes.Length / width} values but its shape needs {elements}.", nameof(shape));
        return new SafeTensorsBlobEntry(name, dtype, shape, bytes.ToArray());
    }
}

