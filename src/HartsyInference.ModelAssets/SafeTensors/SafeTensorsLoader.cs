using System.Collections.ObjectModel;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>Loads tensors from safetensors files via memory-mapping. The file format is: 8-byte LE uint64 header length, then JSON header, then contiguous tensor data.</summary>
public sealed class SafeTensorsLoader : IDisposable
{
    private readonly object _gate = new();
    private MmapHandle? _handle;
    private int _disposed;

    /// <summary>Tensor name → descriptor mapping from the parsed header.</summary>
    public IReadOnlyDictionary<string, SafeTensorDescriptor> Descriptors { get; private set; } =
        ReadOnlyDictionary<string, SafeTensorDescriptor>.Empty;

    /// <summary>String entries of the header's <c>__metadata__</c> object, or null when the file has none. Values that are themselves JSON (e.g. LTX's <c>config</c>) are returned verbatim for the caller to parse.</summary>
    public IReadOnlyDictionary<string, string>? Metadata { get; private set; }

    /// <summary>Length of the mapping the descriptors came from, even when its original path has been replaced.</summary>
    internal long MappedBytes => _handle?.ByteLength ?? 0;

    /// <summary>File path of the loaded safetensors file.</summary>
    public string FilePath { get; private set; } = string.Empty;

    /// <summary>Releases the previous mapping before loading a safetensors file. A failed load leaves the loader empty.</summary>
    public void Load(string filePath) => Replace(filePath, null);

    /// <summary>Map the verified stream without reopening its path. The loader takes ownership of
    /// the stream and closes it if parsing fails or when the mapping is released.</summary>
    internal void LoadOwned(FileStream source)
    {
        ArgumentNullException.ThrowIfNull(source);
        Replace(null, source);
    }

    private void Replace(string? filePath, FileStream? source)
    {
        lock (_gate)
        {
            MmapHandle? pending = null;
            try
            {
                ObjectDisposedException.ThrowIf(_disposed != 0, this);
                ReleaseMapping();
                if (source is null)
                {
                    pending = MmapHandle.OpenRead(filePath!);
                }
                else
                {
                    string path = source.Name;
                    FileStream transfer = source;
                    source = null; // OpenReadOwned closes the stream even if mapping fails.
                    pending = MmapHandle.OpenReadOwned(transfer, path);
                }
                SafeTensorHeader header = ReadHeader(pending);
                FilePath = pending.FilePath;
                Descriptors = header.Tensors;
                Metadata = header.Metadata;
                _handle = pending;
                pending = null;
            }
            finally
            {
                pending?.Dispose();
                source?.Dispose();
            }
        }
    }

    private void ReleaseMapping()
    {
        MmapHandle? previous = _handle;
        _handle = null;
        FilePath = string.Empty;
        Descriptors = ReadOnlyDictionary<string, SafeTensorDescriptor>.Empty;
        Metadata = null;
        previous?.Dispose();
    }

    private static unsafe SafeTensorHeader ReadHeader(MmapHandle mapping)
    {
        byte* basePtr = mapping.BasePointer;
        long fileLength = mapping.ByteLength;

        if (fileLength < 8)
            throw new HartsyInference.Core.Exceptions.HartsyInferenceException($"Safetensors file too small: {fileLength} bytes.");

        long headerLength = SafeTensorHeaderReader.CheckHeaderLength(
            *(ulong*)basePtr, fileLength, SafeTensorHeaderReader.DefaultMaxHeaderBytes, mapping.FilePath);
        byte[] headerJson = new ReadOnlySpan<byte>(basePtr + 8, (int)headerLength).ToArray();
        // Loading stays lenient on span-vs-shape: converters and planners open data-less header stubs.
        return SafeTensorHeaderReader.Parse(headerJson, headerLength, fileLength, mapping.FilePath, verifyByteLength: false);
    }

    /// <summary>Returns a borrowed tensor. Finish using it before reloading or disposing the loader.</summary>
    public Tensor GetTensor(string name)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed != 0, this);
            return BorrowTensor(name);
        }
    }

    private unsafe Tensor BorrowTensor(string name, string? opaqueComplexName = null)
    {
        if (_handle is null)
            throw new InvalidOperationException("No safetensors file loaded. Call Load() first.");

        if (!Descriptors.TryGetValue(name, out SafeTensorDescriptor? descriptor))
            throw new KeyNotFoundException($"Tensor '{name}' not found in safetensors file '{FilePath}'.");

        if (name != opaqueComplexName || !descriptor.DType.IsComplex)
            SafeTensorDTypes.ThrowIfNotMaterialisable(descriptor.DType, name, FilePath);
        void* dataPtr = _handle.PointerAt(descriptor.DataOffset);
        Tensor tensor = new Tensor(dataPtr, descriptor.Shape, descriptor.DType);
        // Root the mmap so the borrowed pointer can't dangle if the caller keeps the tensor but drops the loader
        // reference (e.g. a helper that returns only GetAllTensors()). Explicit Dispose() still tears it down — the
        // documented "don't dispose the loader while using its tensors" contract is unchanged.
        tensor.SetKeepAlive(_handle);
        TensorFileExtents.Register(tensor, _handle, descriptor.DataOffset);
        return tensor;
    }

    /// <summary>Returns all tensors. Finish using these borrowed tensors before reloading or disposing the loader.</summary>
    public Dictionary<string, Tensor> GetAllTensors() => GetAllTensors(opaqueComplexName: null);

    /// <summary>A converter can preserve a named complex buffer byte for byte. It must never compute on it.</summary>
    internal Dictionary<string, Tensor> GetAllTensors(string? opaqueComplexName)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed != 0, this);
            Dictionary<string, Tensor> tensors = new(Descriptors.Count);
            foreach (string name in Descriptors.Keys)
            {
                tensors[name] = BorrowTensor(name, opaqueComplexName);
            }
            return tensors;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
                ReleaseMapping();
        }
    }
}

/// <summary>Describes a single tensor entry in a safetensors file header.</summary>
public sealed class SafeTensorDescriptor
{
    /// <summary>Tensor name from the header.</summary>
    public required string Name { get; init; }

    /// <summary>Data type of the tensor.</summary>
    public required DType DType { get; init; }

    /// <summary>Shape of the tensor.</summary>
    public required TensorShape Shape { get; init; }

    /// <summary>Byte offset from the start of the file to this tensor's data.</summary>
    public required long DataOffset { get; init; }

    /// <summary>Total byte size of this tensor's data.</summary>
    public required long ByteLength { get; init; }
}
