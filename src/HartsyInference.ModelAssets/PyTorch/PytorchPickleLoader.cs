using System.IO.Compression;
using System.IO.MemoryMappedFiles;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.PyTorch;

/// <summary>Loads a PyTorch <c>.pt</c> / <c>.pth</c> checkpoint (the modern <c>torch.save</c> ZIP container) into a <c>Dictionary&lt;string, Tensor&gt;</c>, mirroring <see cref="SafeTensors.SafeTensorsLoader"/>'s surface so any model loader can consume <c>.pt</c>-only checkpoints (Hunyuan-GameCraft, Cosmos, …). Implements a <b>safe-subset</b> pickle VM (no arbitrary code execution): it recognizes only the opcodes and the two torch reduce functions (<c>torch._utils._rebuild_tensor_v2</c> + storage <c>persistent_id</c>) that a flat <c>state_dict</c> emits. Tensors are materialized into owned native memory (one copy), so the loader can be disposed immediately after <see cref="GetAllTensors"/>.
/// <para><b>Validation-gated:</b> exact storage-type → dtype coverage and any non-contiguous/shared-storage edge cases are confirmed against a real checkpoint dump. Quantized storages are not supported (weights are F32/F16/BF16/int).</para></summary>
public sealed class PytorchPickleLoader : IDisposable
{
    private readonly Dictionary<string, Tensor> _tensors = [];
    private ZipArchive? _lazyZip;
    private Stream? _cursorStream;
    private string? _cursorKey;
    private long _cursorPosition;
    private Dictionary<string, PickleTensor>? _lazyMetas;
    private int _disposed;

    /// <summary>Whether <paramref name="filePath"/> starts like a modern (ZIP) <c>torch.save</c> file, the only format <see cref="OpenLazy"/> reads.</summary>
    public static bool IsZipCheckpoint(string filePath)
    {
        Span<byte> magic = stackalloc byte[2];
        using FileStream stream = File.OpenRead(filePath);
        return stream.Read(magic) == 2 && magic[0] == 0x50 && magic[1] == 0x4b;
    }

    /// <summary>Tensor name → metadata (shape/dtype) parsed from the pickle.</summary>
    public IReadOnlyDictionary<string, PytorchTensorDescriptor> Descriptors { get; private set; }
        = new Dictionary<string, PytorchTensorDescriptor>();

    /// <summary>Path of the loaded checkpoint.</summary>
    public string FilePath { get; private set; } = string.Empty;

    /// <summary>Tensors present in the checkpoint that a non-recursive <see cref="Load"/> did not load, because they
    /// sit under a second wrapper or deeper than the one envelope it descends. Zero after a recursive load.</summary>
    public int SkippedTensorCount { get; private set; }

    /// <summary>Tensor count under each top-level dict-valued entry of the checkpoint root, so a caller can tell the
    /// user what a partial load left out.</summary>
    public IReadOnlyDictionary<string, int> WrapperTensorCounts { get; private set; } = new Dictionary<string, int>();

    /// <summary>Opens the <c>.pt</c> ZIP, parses <c>data.pkl</c>, and materializes every tensor into owned memory.
    /// <para>When <paramref name="recursiveFlatten"/> is true, a multi-module checkpoint — a dict whose values are themselves state-dicts (e.g. Kokoro's <c>{bert:{…}, predictor:{…}, decoder:{…}}</c>) — is flattened into fully-qualified dotted keys (<c>bert.embeddings.weight</c>, …) covering EVERY module. The default (false) keeps the legacy behavior: load top-level tensors, else descend one wrapper envelope.</para></summary>
    public void Load(string filePath, bool recursiveFlatten = false)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_lazyZip is not null)
            throw new InvalidOperationException("This loader already holds a checkpoint.");
        FilePath = filePath;

        // Sniff the container: "PK\x03\x04" = modern torch.save ZIP; 0x80 = a raw pickle stream (legacy pre-2019
        // torch.save). AudioGen/MusicGen ship their T5 text encoder in the legacy format.
        Span<byte> magic = stackalloc byte[2];
        using (FileStream fs = File.OpenRead(filePath))
            if (fs.Read(magic) < 2) throw new InvalidOperationException($"'{filePath}' is too small to be a torch checkpoint.");

        if (magic[0] == 0x50 && magic[1] == 0x4b) { LoadZip(filePath, recursiveFlatten); return; }        // "PK"
        if (magic[0] == 0x80) { LoadLegacy(filePath, recursiveFlatten); return; }                          // pickle PROTO
        throw new InvalidOperationException($"'{filePath}' is not a recognized torch checkpoint (magic 0x{magic[0]:x2}{magic[1]:x2}).");
    }

    /// <summary>Modern <c>torch.save</c> path: a ZIP whose <c>data.pkl</c> holds the pickle and whose <c>data/&lt;key&gt;</c> entries hold each storage's raw bytes.</summary>
    private unsafe void LoadZip(string filePath, bool recursiveFlatten)
    {
        using ZipArchive zip = ZipFile.OpenRead(filePath);
        Dictionary<string, PickleTensor> metas = ParseZipMetas(zip, filePath, recursiveFlatten);

        Dictionary<string, PytorchTensorDescriptor> descriptors = new(metas.Count);
        foreach ((string name, PickleTensor meta) in metas)
        {
            TensorShape shape = new(meta.Size);
            Tensor t = new(shape, meta.Storage.DType);
            _tensors[name] = t;
            ReadStorageInto(zip, meta, (byte*)t.DataPointer, shape.ElementCount * meta.Storage.DType.SizeInBytes);
            bool reordered = MakeRowMajor(t, meta.Size, meta.Stride, meta.Storage.DType);
            descriptors[name] = new PytorchTensorDescriptor { Name = name, DType = meta.Storage.DType, Shape = shape, RequiresReorder = reordered };
        }
        Descriptors = descriptors;
    }

    /// <summary>Opens a modern (ZIP) <c>torch.save</c> checkpoint and parses its tensor table without reading any tensor: <see cref="Descriptors"/> is filled and <see cref="ReadTensor"/> reads one tensor at a time. For checkpoints
    /// too large to hold whole, such as a 12 GB F32 state dict that is narrowed to F16 per tensor. The same safe pickle subset as <see cref="Load"/> parses the table; nothing in the file is executed.</summary>
    /// <exception cref="NotSupportedException">The file is a legacy (non-ZIP) checkpoint, which has to be read whole with <see cref="Load"/>.</exception>
    public void OpenLazy(string filePath, bool recursiveFlatten = false)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_lazyZip is not null || _tensors.Count != 0)
            throw new InvalidOperationException("This loader already holds a checkpoint.");
        Span<byte> magic = stackalloc byte[2];
        using (FileStream fs = File.OpenRead(filePath))
            if (fs.Read(magic) < 2 || magic[0] != 0x50 || magic[1] != 0x4b)
                throw new NotSupportedException($"'{filePath}' is not a ZIP torch checkpoint; only that format can be read tensor by tensor.");
        OpenLazyZip(ZipFile.OpenRead(filePath), filePath, recursiveFlatten);
    }

    /// <summary>As <see cref="OpenLazy(string, bool)"/> for a <c>torch.save</c> ZIP held in a seekable <paramref name="zipStream"/> (one tensor of a distributed checkpoint, say). The caller keeps the stream open until the loader is disposed and then disposes it.</summary>
    public void OpenLazy(Stream zipStream, string label, bool recursiveFlatten = false)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(zipStream);
        if (_lazyZip is not null || _tensors.Count != 0)
            throw new InvalidOperationException("This loader already holds a checkpoint.");
        OpenLazyZip(new ZipArchive(zipStream, ZipArchiveMode.Read, leaveOpen: true), label, recursiveFlatten);
    }

    private void OpenLazyZip(ZipArchive zip, string filePath, bool recursiveFlatten)
    {
        try
        {
            Dictionary<string, PickleTensor> metas = ParseZipMetas(zip, filePath, recursiveFlatten);
            Dictionary<string, PytorchTensorDescriptor> descriptors = new(metas.Count);
            foreach ((string name, PickleTensor meta) in metas)
            {
                TensorShape shape = new(meta.Size);
                descriptors[name] = new PytorchTensorDescriptor
                {
                    Name = name, DType = meta.Storage.DType, Shape = shape,
                    StorageKey = meta.Storage.Key, StorageByteOffset = meta.Offset * meta.Storage.DType.SizeInBytes,
                    RequiresReorder = RequiresReorder(shape, meta.Stride),
                };
            }

            FilePath = filePath;
            Descriptors = descriptors;
            _lazyMetas = metas;
            _lazyZip = zip;
        }
        catch
        {
            zip.Dispose();
            throw;
        }
    }

    /// <summary>Reads one tensor of a checkpoint opened with <see cref="OpenLazy"/> into new memory the caller owns, converted to <paramref name="convertTo"/> when given. At most the tensor and its converted copy are alive at once.
    /// <para>A ZIP entry cannot be seeked, so reading a tensor means reading the entry up to it. Some checkpoints keep every tensor as a view of one storage entry (Hunyuan3D-Omni's DiT: a single 12 GB entry): the loader keeps the
    /// entry open between calls and continues from where the last tensor ended, so reading the tensors in ascending (<see cref="PytorchTensorDescriptor.StorageKey"/>, <see cref="PytorchTensorDescriptor.StorageByteOffset"/>) order
    /// is one pass over the file; a tensor behind the cursor, or a second tensor at the same offset (an alias), restarts the entry from its beginning, which for a 12 GB entry costs a full read.</para></summary>
    public unsafe Tensor ReadTensor(string name, DType? convertTo = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_lazyZip is null || _lazyMetas is null)
            throw new InvalidOperationException("ReadTensor needs a checkpoint opened with OpenLazy.");
        if (!_lazyMetas.TryGetValue(name, out PickleTensor? meta))
            throw new KeyNotFoundException($"'{FilePath}' has no tensor '{name}'.");
        TensorShape shape = new(meta.Size);
        Tensor raw = new(shape, meta.Storage.DType);
        try
        {
            ReadFromCursor(_lazyZip, meta, (byte*)raw.DataPointer, shape.ElementCount * meta.Storage.DType.SizeInBytes);
            MakeRowMajor(raw, meta.Size, meta.Stride, meta.Storage.DType);
            if (convertTo is null || convertTo == raw.DType)
                return raw;
            Tensor converted = raw.CastTo(convertTo.Value);
            raw.Dispose();
            return converted;
        }
        catch
        {
            raw.Dispose();
            throw;
        }
    }

    private unsafe void ReadFromCursor(ZipArchive zip, PickleTensor meta, byte* dst, long byteCount)
    {
        string key = meta.Storage.Key;
        long start = meta.Offset * meta.Storage.DType.SizeInBytes;
        if (_cursorStream is null || _cursorKey != key || _cursorPosition > start)
        {
            _cursorStream?.Dispose();
            _cursorStream = null;
            ZipArchiveEntry entry = FindEntry(zip, "/data/" + key, "data/" + key)
                ?? throw new InvalidOperationException($"Missing storage blob 'data/{key}'.");
            _cursorStream = entry.Open();
            _cursorKey = key;
            _cursorPosition = 0;
        }

        Stream s = _cursorStream;
        const int BufSize = 81920;
        byte* buf = stackalloc byte[BufSize];
        Span<byte> span = new(buf, BufSize);
        for (long skip = start - _cursorPosition; skip > 0;)
        {
            int got = s.Read(span[..(int)Math.Min(skip, BufSize)]);
            if (got <= 0) throw new EndOfStreamException("Truncated storage blob (skip).");
            skip -= got;
        }

        long pos = 0;
        while (pos < byteCount)
        {
            int got = s.Read(new Span<byte>(dst + pos, (int)Math.Min(byteCount - pos, 1 << 24)));
            if (got <= 0) throw new EndOfStreamException("Truncated storage blob (data).");
            pos += got;
        }

        _cursorPosition = start + byteCount;
    }

    private Dictionary<string, PickleTensor> ParseZipMetas(ZipArchive zip, string filePath, bool recursiveFlatten)
    {
        ZipArchiveEntry pkl = FindEntry(zip, "/data.pkl", "data.pkl")
            ?? throw new InvalidOperationException($"'{filePath}' is not a torch ZIP checkpoint (no data.pkl).");

        byte[] pickle;
        using (Stream s = pkl.Open()) { using MemoryStream ms = new(); s.CopyTo(ms); pickle = ms.ToArray(); }

        object? root = new PickleMachine(pickle).Run();
        Dictionary<string, PickleTensor> metas = [];
        if (recursiveFlatten)
        {
            FlattenStateDictRecursive(root, "", metas);
            if (metas.Count == 0) throw new InvalidOperationException("No tensors found in checkpoint.");
        }
        else
        {
            FlattenStateDict(root, metas);
            SkippedTensorCount = CountTensors(root) - metas.Count;
            WrapperTensorCounts = CountWrappers(root);
        }

        return metas;
    }

    /// <summary>Read a legacy torch tensor table and storage extents without materializing tensors.</summary>
    internal static IReadOnlyDictionary<string, PytorchTensorDescriptor> InspectLegacy(string filePath)
    {
        using PytorchPickleLoader reader = new();
        reader.LoadLegacy(filePath, recursiveFlatten: false, inspect: true);
        return reader.Descriptors;
    }

    private unsafe void LoadLegacy(string filePath, bool recursiveFlatten, bool inspect = false)
    {
        // Memory-map instead of File.ReadAllBytes: a legacy T5 encoder (e.g. t5-large's 2.9 GB pytorch_model.bin)
        // exceeds the 2 GB managed-array cap ReadAllBytes enforces. The mapped pointer has no such limit and the
        // storage-table walk below needs 64-bit offsets into the multi-GB tail anyway.
        using FileStream source = File.OpenRead(filePath);
        long length = source.Length;
        if (length < 2) throw new InvalidDataException("Expected a legacy torch checkpoint.");
        using MemoryMappedFile mmf = MemoryMappedFile.CreateFromFile(source, mapName: null, capacity: 0, MemoryMappedFileAccess.Read,
            HandleInheritability.None, leaveOpen: true);
        using MemoryMappedViewAccessor acc = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* pAll = null;
        acc.SafeMemoryMappedViewHandle.AcquirePointer(ref pAll);
        try
        {
            LoadLegacyCore(pAll + acc.PointerOffset, Math.Min(length, acc.Capacity), recursiveFlatten, inspect);
        }
        finally
        {
            acc.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    private unsafe void LoadLegacyCore(byte* pAll, long length, bool recursiveFlatten, bool inspect)
    {
        if (length < 2 || pAll[0] != 0x80) throw new InvalidDataException("Expected a legacy torch checkpoint.");
        // Keep previews bounded even when the eager loader supports a larger metadata table.
        int headLen = (int)Math.Min(length, (inspect ? 2L : 256L) * 1024 * 1024);
        // The parser borrows only the mapped pages it reaches. A short header in a large storage
        // no longer allocates and copies the entire 256 MiB eager metadata window.
        ReadOnlySpan<byte> head = new(pAll, headLen);

        // Five sequential pickle streams over the SAME buffer; each Run() stops at its '.' opcode and reports the
        // offset just past it, which seeds the next stream.
        int off = 0;
        off = RunPickle(head, off, out _);                                                  // 1: MAGIC_NUMBER
        off = RunPickle(head, off, out _);                                                  // 2: PROTOCOL_VERSION
        off = RunPickle(head, off, out _);                                                  // 3: sys_info
        off = RunPickle(head, off, out object? root);                                       // 4: state_dict
        off = RunPickle(head, off, out object? keysObj);                                    // 5: storage-key list
        if (off > headLen) throw new InvalidOperationException("Legacy checkpoint metadata exceeds the header window.");

        Dictionary<string, PickleTensor> metas = [];
        if (recursiveFlatten)
        {
            FlattenStateDictRecursive(root, "", metas);
            if (metas.Count == 0) throw new InvalidOperationException("No tensors found in checkpoint.");
        }
        else
        {
            FlattenStateDict(root, metas);
            SkippedTensorCount = CountTensors(root) - metas.Count;
            WrapperTensorCounts = CountWrappers(root);
        }

        if (keysObj is not List<object?> keyList)
            throw new InvalidOperationException("Legacy checkpoint is missing its storage-key list (stream 5).");

        // dtype/element-size per storage key comes from the tensors that reference it.
        Dictionary<string, DType> keyDType = [];
        foreach (PickleTensor mt in metas.Values) keyDType[mt.Storage.Key] = mt.Storage.DType;

        // Walk the appended storage region once, recording where each key's data bytes start. Each record is an
        // int64 element count followed by numel * element_size raw bytes; records are packed with no padding.
        Dictionary<string, (long Offset, long Length)> storage = new(keyList.Count);
        long p = off;
        foreach (object? ko in keyList)
        {
            string key = ko as string ?? throw new InvalidOperationException("Legacy storage key is not a string.");
            if (p > length - sizeof(long)) throw new EndOfStreamException("Truncated legacy storage table.");
            long numel = *(long*)(pAll + p);
            p += 8;
            if (numel < 0) throw new InvalidDataException("Invalid legacy storage size.");
            if (!keyDType.TryGetValue(key, out DType dt))
                throw new InvalidOperationException($"Legacy storage '{key}' is unreferenced (unknown element size); cannot advance.");
            long size = checked(numel * dt.SizeInBytes);
            storage[key] = (p, size);
            p = checked(p + size);
            if (p > length) throw new EndOfStreamException($"Legacy storage '{key}' runs past end of file.");
        }

        Dictionary<string, PytorchTensorDescriptor> descriptors = new(metas.Count);
        foreach ((string name, PickleTensor meta) in metas)
        {
            TensorShape shape = new(meta.Size);
            long byteCount = checked(shape.ElementCount * meta.Storage.DType.SizeInBytes);
            long offset = checked(meta.Offset * meta.Storage.DType.SizeInBytes);
            if (!storage.TryGetValue(meta.Storage.Key, out (long Offset, long Length) range)
                || offset < 0 || byteCount < 0 || offset > range.Length - byteCount)
                throw new EndOfStreamException($"Tensor '{name}' storage out of range.");
            bool reordered = RequiresReorder(shape, meta.Stride);
            if (!inspect)
            {
                Tensor t = new(shape, meta.Storage.DType);
                _tensors[name] = t;
                Buffer.MemoryCopy(pAll + range.Offset + offset, (byte*)t.DataPointer, byteCount, byteCount);
                if (reordered) MakeRowMajor(t, meta.Size, meta.Stride, meta.Storage.DType);
            }
            descriptors[name] = new PytorchTensorDescriptor { Name = name, DType = meta.Storage.DType, Shape = shape, RequiresReorder = reordered };
        }
        Descriptors = descriptors;
    }

    /// <summary>Runs one pickle stream starting at <paramref name="start"/>, yields its unpickled root, and returns the offset just past its STOP opcode (i.e. the start of the next stream).</summary>
    private static int RunPickle(ReadOnlySpan<byte> buf, int start, out object? result)
    {
        PickleMachine m = new(buf, start);
        result = m.Run();
        return m.Position;
    }

    /// <summary>All tensors as name → owned Tensor. Valid until <see cref="Dispose"/>.</summary>
    public Dictionary<string, Tensor> GetAllTensors()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return new Dictionary<string, Tensor>(_tensors);
    }

    /// <summary>Reorders a just-materialized tensor from its torch STORAGE order into row-major (C-contiguous) order when the tensor's <paramref name="stride"/> is non-contiguous (e.g. a transposed <c>.t()</c> view, which <c>torch.save</c> preserves as size + non-row-major stride over shared storage). The raw copy above wrote the storage bytes as-is; for a contiguous stride that is already correct (no-op fast path), but for a view it yields the transpose — which silently mis-loads e.g. bert-base-uncased Linear weights. Gathers each row-major element from its strided source position. Only fires for the rare non-contiguous case.</summary>
    private static unsafe bool MakeRowMajor(Tensor t, long[] size, long[] stride, DType dt)
    {
        if (!RequiresReorder(t.Shape, stride)) return false;
        int nd = size.Length;
        long n = t.ElementCount;
        int es = dt.SizeInBytes;
        byte* data = (byte*)t.DataPointer;
        byte* tmp = (byte*)System.Runtime.InteropServices.NativeMemory.Alloc((nuint)(n * es));
        try
        {
            Buffer.MemoryCopy(data, tmp, n * es, n * es);           // tmp = storage-order bytes we just read
            long[] idx = new long[nd];
            for (long r = 0; r < n; r++)
            {
                long srcElem = 0;
                for (int k = 0; k < nd; k++) srcElem += idx[k] * stride[k];
                Buffer.MemoryCopy(tmp + srcElem * es, data + r * es, es, es);
                for (int k = nd - 1; k >= 0; k--) { if (++idx[k] < size[k]) break; idx[k] = 0; }
            }
        }
        finally { System.Runtime.InteropServices.NativeMemory.Free(tmp); }
        return true;
    }

    private static bool RequiresReorder(in TensorShape shape, long[]? stride)
    {
        if (stride is null || stride.Length != shape.Rank) return false;
        for (int i = 0; i < stride.Length; i++)
            if (stride[i] != shape.Stride(i)) return true;
        return false;
    }

    private static unsafe void ReadStorageInto(ZipArchive zip, PickleTensor meta, byte* dst, long byteCount)
    {
        ZipArchiveEntry entry = FindEntry(zip, "/data/" + meta.Storage.Key, "data/" + meta.Storage.Key)
            ?? throw new InvalidOperationException($"Missing storage blob 'data/{meta.Storage.Key}'.");
        long skip = meta.Offset * meta.Storage.DType.SizeInBytes;
        using Stream s = entry.Open();
        const int BufSize = 81920;
        byte* buf = stackalloc byte[BufSize];
        Span<byte> span = new(buf, BufSize);
        // Skip the storage_offset prefix (usually 0 for a flat state_dict).
        while (skip > 0)
        {
            int got = s.Read(span[..(int)Math.Min(skip, BufSize)]);
            if (got <= 0) throw new EndOfStreamException("Truncated storage blob (skip).");
            skip -= got;
        }
        long pos = 0, remaining = byteCount;
        while (remaining > 0)
        {
            int got = s.Read(span[..(int)Math.Min(remaining, BufSize)]);
            if (got <= 0) throw new EndOfStreamException("Truncated storage blob (data).");
            Buffer.MemoryCopy(buf, dst + pos, got, got);
            pos += got;
            remaining -= got;
        }
    }

    private static ZipArchiveEntry? FindEntry(ZipArchive zip, string suffix, string exact)
    {
        foreach (ZipArchiveEntry e in zip.Entries)
            if (e.FullName == exact || e.FullName.EndsWith(suffix, StringComparison.Ordinal))
                return e;
        return null;
    }

    /// <summary>Collects every <see cref="PickleTensor"/> in the unpickled object, descending one wrapper level (e.g. a <c>{"module": {...}}</c> or <c>{"state_dict": {...}}</c> envelope) if the top level holds no tensors.</summary>
    private static void FlattenStateDict(object? root, Dictionary<string, PickleTensor> outMap)
    {
        // torch.save(tensor) writes the tensor as the root object, with no dict wrapper (ACE-Step's silence_latent.pt).
        if (root is PickleTensor bare)
        {
            outMap["data"] = bare;
            return;
        }
        if (root is not Dictionary<string, object?> dict)
            throw new InvalidOperationException("Checkpoint root is not a dict/state_dict.");

        bool anyTop = false;
        foreach ((string k, object? v) in dict)
            if (v is PickleTensor t) { outMap[k] = t; anyTop = true; }

        if (anyTop) return;
        // No tensors at the top — descend into the first dict-valued wrapper.
        foreach ((_, object? v) in dict)
            if (v is Dictionary<string, object?> inner)
            {
                foreach ((string ik, object? iv) in inner)
                    if (iv is PickleTensor it) outMap[ik] = it;
                if (outMap.Count > 0) return;
            }
        if (outMap.Count == 0) throw new InvalidOperationException("No tensors found in checkpoint.");
    }

    /// <summary>Recursively flattens nested dicts into fully-qualified dotted keys, visiting every module (unlike <see cref="FlattenStateDict"/>, which descends only one wrapper and drops the prefix). Non-tensor, non-dict leaves (version ints, metadata) are ignored.</summary>
    private static Dictionary<string, int> CountWrappers(object? root)
    {
        Dictionary<string, int> counts = new(StringComparer.Ordinal);
        if (root is Dictionary<string, object?> dict)
        {
            foreach ((string key, object? value) in dict)
            {
                if (value is Dictionary<string, object?>)
                {
                    counts[key] = CountTensors(value);
                }
            }
        }
        return counts;
    }

    private static int CountTensors(object? node) => node switch
    {
        PickleTensor => 1,
        Dictionary<string, object?> dict => dict.Values.Sum(CountTensors),
        _ => 0,
    };

    private static void FlattenStateDictRecursive(object? node, string prefix, Dictionary<string, PickleTensor> outMap)
    {
        if (node is PickleTensor t)
        {
            // A bare-tensor root (torch.save(tensor, path), e.g. IndexTTS-2's feat1.pt/feat2.pt) has no key of its
            // own — name it "data" for the same reason the non-recursive FlattenStateDict does.
            outMap[prefix.Length > 0 ? prefix : "data"] = t;
            return;
        }
        if (node is Dictionary<string, object?> dict)
        {
            foreach ((string k, object? v) in dict)
            {
                FlattenStateDictRecursive(v, prefix.Length == 0 ? k : $"{prefix}.{k}", outMap);
            }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor t in _tensors.Values) t.Dispose();
        _tensors.Clear();
        _cursorStream?.Dispose();
        _cursorStream = null;
        _lazyZip?.Dispose();
        _lazyZip = null;
        _lazyMetas = null;
    }
}

/// <summary>Shape/dtype descriptor for a tensor in a <c>.pt</c> checkpoint.</summary>
public sealed class PytorchTensorDescriptor
{
    public required string Name { get; init; }
    public required DType DType { get; init; }
    public required TensorShape Shape { get; init; }

    /// <summary>True when loading uses a temporary copy of the source storage to restore row-major order.
    /// That copy is released before any dtype conversion.</summary>
    public bool RequiresReorder { get; init; }

    /// <summary>The storage entry the tensor is a view of (set by <see cref="PytorchPickleLoader.OpenLazy"/>).</summary>
    public string StorageKey { get; init; } = string.Empty;

    /// <summary>Where the tensor starts inside its storage, in bytes (set by <see cref="PytorchPickleLoader.OpenLazy"/>).</summary>
    public long StorageByteOffset { get; init; }
}
