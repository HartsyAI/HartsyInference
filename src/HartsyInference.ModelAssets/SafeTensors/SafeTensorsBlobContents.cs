using System.Runtime.InteropServices;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>A safetensors file held in memory, its header read and validated: the arrays by name, and the string notes.</summary>
public sealed class SafeTensorsBlobContents
{
    private readonly ReadOnlyMemory<byte> _bytes;

    internal SafeTensorsBlobContents(ReadOnlyMemory<byte> bytes, SafeTensorHeader header)
    {
        _bytes = bytes;
        Header = header;
    }

    /// <summary>The validated header.</summary>
    public SafeTensorHeader Header { get; }

    /// <summary>The string notes of the header; empty when it has none.</summary>
    public IReadOnlyDictionary<string, string> Metadata => Header.Metadata ?? new Dictionary<string, string>();

    /// <summary>The array names, in header order.</summary>
    public IEnumerable<string> Names => Header.Tensors.Keys;

    /// <summary>What the header says about <paramref name="name"/>.</summary>
    public bool TryGet(string name, out SafeTensorDescriptor descriptor)
    {
        bool found = Header.Tensors.TryGetValue(name, out SafeTensorDescriptor? value);
        descriptor = value!;
        return found;
    }

    /// <summary>The bytes of an array.</summary>
    public ReadOnlyMemory<byte> Data(string name)
    {
        SafeTensorDescriptor descriptor = Header.Tensors[name];
        return _bytes.Slice(checked((int)descriptor.DataOffset), checked((int)descriptor.ByteLength));
    }

    /// <summary>An I32 array, copied out.</summary>
    public int[] Ints(string name) => Copy<int>(name, DType.I32);

    /// <summary>An F32 array, copied out.</summary>
    public float[] Floats(string name) => Copy<float>(name, DType.F32);

    private T[] Copy<T>(string name, DType expected) where T : unmanaged
    {
        SafeTensorDescriptor descriptor = Header.Tensors[name];
        if (descriptor.DType != expected) throw new HartsyInferenceException($"Array '{name}' is {descriptor.DType.Name}, not {expected.Name}.");
        T[] values = new T[descriptor.ByteLength / System.Runtime.CompilerServices.Unsafe.SizeOf<T>()];
        MemoryMarshal.AsBytes(values.AsSpan()).Clear();
        Data(name).Span.CopyTo(MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }
}

