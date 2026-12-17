using System.Runtime.InteropServices;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Audio;

/// <summary>One saved array of a stage bundle: its element type, shape and little-endian bytes.</summary>
internal sealed record StageArray(DType DType, long[] Shape, byte[] Data)
{
    /// <summary>An I32 array of <paramref name="shape"/> over <paramref name="values"/>.</summary>
    internal static StageArray OfInts(ReadOnlySpan<int> values, params long[] shape) => new(DType.I32, shape, MemoryMarshal.AsBytes(values).ToArray());

    /// <summary>An F32 array of <paramref name="shape"/> over <paramref name="values"/>.</summary>
    internal static StageArray OfFloats(ReadOnlySpan<float> values, params long[] shape) => new(DType.F32, shape, MemoryMarshal.AsBytes(values).ToArray());

    /// <summary>Elements the shape holds.</summary>
    internal long Elements => Shape.Aggregate(1L, (all, dim) => all * dim);

    /// <summary>The values of an I32 array.</summary>
    internal int[] Ints() => Read<int>(DType.I32);

    /// <summary>The values of an F32 array.</summary>
    internal float[] Floats() => Read<float>(DType.F32);

    private T[] Read<T>(DType expected) where T : unmanaged
    {
        if (DType != expected) throw new InvalidOperationException($"The array is {DType.Name}, not {expected.Name}.");
        T[] values = new T[Data.Length / System.Runtime.CompilerServices.Unsafe.SizeOf<T>()];
        Data.CopyTo(MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }
}
