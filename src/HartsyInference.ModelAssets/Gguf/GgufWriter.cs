using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.ModelAssets.Gguf;

/// <summary>Writes a GGUF v3 file. Inverse of <see cref="GgufLoader"/> — same on-disk format. Two-pass design: the caller registers tensors first (each gets a relative offset assigned in registration order), then <see cref="Finalize"/> writes the header + descriptor table + zero-padded data section.
///
/// <para><b>Usage</b>:</para>
/// <code>
/// using GgufWriter w = new(outputPath);
/// w.SetMetadata("general.architecture", "flux");
/// w.SetMetadata("general.alignment", (ulong)32);
/// w.AddTensor("blk.0.attn_q.weight", quantizedTensor);  // tensor stays untouched until Flush
/// w.AddTensor("blk.0.attn_k.weight", quantizedTensor2);
/// w.Flush();
/// </code>
///
/// <para>The writer does not quantize. Pass already-quantized tensors. Use <see cref="GgufQuantizer"/> for the safetensors → GGUF orchestration that handles quantization + writing in one pass.</para></summary>
public sealed class GgufWriter : IDisposable
{
    private const uint GgufMagic = 0x46554747; // "GGUF" bytes 47 47 55 46 read as little-endian uint32 — matches real city96 / unsloth files.
    private const uint GgufVersion = 3;
    private const long DefaultAlignment = 32;

    private readonly string _outputPath;
    private readonly Dictionary<string, object> _metadata = new();
    private readonly List<TensorEntry> _tensors = new();
    private int _disposed;

    private sealed class TensorEntry
    {
        public required string Name { get; init; }
        public Tensor? Tensor { get; init; }
        public Func<Tensor>? Produce { get; init; }
        public Action? ReadSource { get; init; }
        public long ProduceOrder { get; init; }
        public required TensorShape Shape { get; init; }
        public required DType DType { get; init; }
        public required uint GgufTypeId { get; init; }
        public long RelativeOffset { get; set; }
    }

    /// <summary>Creates a writer that will produce a GGUF file at <paramref name="outputPath"/> on <see cref="Finalize"/>.</summary>
    public GgufWriter(string outputPath)
    {
        _outputPath = outputPath ?? throw new ArgumentNullException(nameof(outputPath));
        SetMetadata("general.alignment", (ulong)DefaultAlignment);
    }

    /// <summary>Sets a metadata key. Value must be one of the supported GGUF types: bool / sbyte / byte / short / ushort / int / uint / long / ulong / float / double / string, or an array of string / bool / int / uint / float.</summary>
    public void SetMetadata(string key, object value)
    {
        ThrowIfDisposed();
        _metadata[key] = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>Registers a tensor. The tensor's data is read at <see cref="Finalize"/> — caller must keep it alive until then. Throws if the dtype isn't a valid ggml type (i.e. has no canonical type ID).</summary>
    public void AddTensor(string name, Tensor tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        Register(name, tensor.Shape, tensor.DType, tensor, null);
    }

    /// <summary>Registers a tensor whose data is produced only when <see cref="Flush"/> reaches it, so a writer streaming a
    /// model larger than host memory holds one converted tensor at a time. <paramref name="produce"/> must return a tensor of
    /// exactly <paramref name="shape"/> and <paramref name="dtype"/> that the writer owns — an owned buffer or a fresh view
    /// (<see cref="Tensor.Reshape"/>) over borrowed memory, never a shared instance — and the writer disposes it once written.</summary>
    public void AddTensor(string name, TensorShape shape, DType dtype, Func<Tensor> produce) => AddTensor(name, shape, dtype, produce, null, 0);

    /// <summary>Registers a lazily produced tensor (see <see cref="AddTensor(string, TensorShape, DType, Func{Tensor})"/>) that
    /// <see cref="Flush"/> produces in ascending <paramref name="produceOrder"/> (ties in registration order) rather than in registration
    /// order; the file still lays tensors out in registration order, each written at its own offset. <paramref name="readSource"/>, when
    /// given, runs just before the tensor's production, one tensor at a time in production order (never two at once), so whatever it
    /// reads is read front to back and never more than <see cref="ProduceAhead"/> tensors ahead of the write.</summary>
    public void AddTensor(string name, TensorShape shape, DType dtype, Func<Tensor> produce, Action? readSource, long produceOrder)
    {
        ArgumentNullException.ThrowIfNull(produce);
        Register(name, shape, dtype, null, produce, readSource, produceOrder);
    }

    private void Register(string name, TensorShape shape, DType dtype, Tensor? tensor, Func<Tensor>? produce, Action? readSource = null,
        long produceOrder = 0)
    {
        ThrowIfDisposed();
        if (string.IsNullOrEmpty(name)) throw new ArgumentException("Tensor name cannot be empty.", nameof(name));
        if (_tensors.Any(t => t.Name == name))
            throw new ArgumentException($"Duplicate tensor name '{name}'.", nameof(name));
        if (dtype.IsQuantized && shape.ElementCount % dtype.BlockElementCount != 0)
            throw new ArgumentException($"Tensor '{name}' of {shape.ElementCount} elements is not a whole number of {dtype.Name} blocks.", nameof(shape));

        _tensors.Add(new TensorEntry
        {
            Name = name,
            Tensor = tensor,
            Produce = produce,
            ReadSource = readSource,
            ProduceOrder = produceOrder,
            Shape = shape,
            DType = dtype,
            GgufTypeId = MapDTypeToGgufId(dtype),
        });
    }

    /// <summary>Number of tensors registered so far.</summary>
    public int TensorCount => _tensors.Count;

    /// <summary>How many lazily produced tensors are converted at once while <see cref="Flush"/> writes them in order: 1 (the default)
    /// produces each only when it is written; a larger value overlaps that many conversions, holding up to that many converted tensors
    /// in memory. Raise it only when the producers are safe to run concurrently.</summary>
    public int ProduceAhead
    {
        get => _produceAhead;
        set => _produceAhead = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "ProduceAhead must be at least 1.");
    }

    private int _produceAhead = 1;

    /// <summary>Writes the GGUF file. All registered tensors are emitted in registration order.</summary>
    public void Flush()
    {
        ThrowIfDisposed();

        long alignment = (long)(ulong)_metadata["general.alignment"];
        AssignTensorOffsets(alignment);

        using FileStream fs = new(_outputPath, FileMode.Create, FileAccess.Write, FileShare.None);
        using BinaryWriter w = new(fs, Encoding.UTF8, leaveOpen: false);

        w.Write(GgufMagic);
        w.Write(GgufVersion);
        w.Write((ulong)_tensors.Count);
        w.Write((ulong)_metadata.Count);

        foreach (KeyValuePair<string, object> kv in _metadata)
        {
            WriteString(w, kv.Key);
            WriteMetadataValue(w, kv.Value);
        }

        foreach (TensorEntry t in _tensors)
        {
            WriteTensorInfo(w, t);
        }

        long currentPos = fs.Position;
        long padding = AlignUp(currentPos, alignment) - currentPos;
        for (long i = 0; i < padding; i++) w.Write((byte)0);

        long dataStart = fs.Position;
        // Tensors are produced in ProduceOrder (a stable sort, so registration order by default), up to ProduceAhead at a time on the
        // pool, and each is written at its own offset: the layout is the registration order whatever the production order, and a gap
        // the writes skip reads back as zeros, as the alignment padding it stands for.
        int[] order = [.. Enumerable.Range(0, _tensors.Count).OrderBy(i => _tensors[i].ProduceOrder)];
        Dictionary<int, Task<Tensor>> pending = [];
        // Source reads form one chain, so they run one at a time in production order while earlier tensors convert and write.
        Task reads = Task.CompletedTask;
        void Start(int j)
        {
            TensorEntry entry = _tensors[j];
            if (entry.Produce is not { } produce || entry.Tensor is not null) return;
            if (_produceAhead == 1)
            {
                entry.ReadSource?.Invoke();
                pending[j] = Task.FromResult(produce());
                return;
            }
            if (entry.ReadSource is not { } read)
            {
                pending[j] = Task.Run(produce);
                return;
            }
            Task readDone = reads = reads.ContinueWith(_ => read(), CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default);
            pending[j] = readDone.ContinueWith(done =>
            {
                done.GetAwaiter().GetResult();
                return produce();
            }, CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default);
        }
        int started = 0;
        try
        {
            for (int k = 0; k < order.Length; k++)
            {
                while (started < order.Length && started < k + _produceAhead) Start(order[started++]);
                TensorEntry t = _tensors[order[k]];
                fs.Position = dataStart + t.RelativeOffset;
                if (t.Tensor is not null)
                {
                    WriteTensorData(w, t.Tensor);
                    continue;
                }
                using Tensor produced = pending.Remove(order[k], out Task<Tensor>? task) ? task.GetAwaiter().GetResult() : t.Produce!();
                WriteProduced(w, t, produced);
            }
            if (_tensors.Count > 0)
            {
                // A trailing empty tensor writes nothing; the file still ends where the layout does.
                TensorEntry last = _tensors[^1];
                fs.SetLength(Math.Max(fs.Length, dataStart + last.RelativeOffset + last.DType.ComputeByteCount(last.Shape.ElementCount)));
            }
        }
        finally
        {
            // A failure part-way still owns the tensors produced ahead of it.
            foreach (Task<Tensor> task in pending.Values)
            {
                try { task.GetAwaiter().GetResult().Dispose(); }
                catch { /* the failure being reported is the first one */ }
            }
        }
    }

    private static void WriteProduced(BinaryWriter w, TensorEntry entry, Tensor produced)
    {
        if (produced.DType != entry.DType || produced.Shape.ElementCount != entry.Shape.ElementCount)
        {
            throw new InvalidDataException(
                $"Tensor '{entry.Name}' was registered as {entry.Shape} {entry.DType.Name} but produced {produced.Shape} {produced.DType.Name}.");
        }
        WriteTensorData(w, produced);
    }

    private void AssignTensorOffsets(long alignment)
    {
        long offset = 0;
        foreach (TensorEntry t in _tensors)
        {
            offset = AlignUp(offset, alignment);
            t.RelativeOffset = offset;
            offset += t.DType.ComputeByteCount(t.Shape.ElementCount);
        }
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)bytes.Length);
        w.Write(bytes);
    }

    private static void WriteMetadataValue(BinaryWriter w, object value)
    {
        switch (value)
        {
            case byte b: w.Write((uint)0); w.Write(b); break;
            case sbyte sb: w.Write((uint)1); w.Write(sb); break;
            case ushort us: w.Write((uint)2); w.Write(us); break;
            case short s: w.Write((uint)3); w.Write(s); break;
            case uint u: w.Write((uint)4); w.Write(u); break;
            case int i: w.Write((uint)5); w.Write(i); break;
            case float f: w.Write((uint)6); w.Write(f); break;
            case bool b: w.Write((uint)7); w.Write(b ? (byte)1 : (byte)0); break;
            case string str: w.Write((uint)8); WriteString(w, str); break;
            case string[] arr:
                w.Write((uint)9);
                w.Write((uint)8);
                w.Write((ulong)arr.Length);
                foreach (string s in arr) WriteString(w, s);
                break;
            case bool[] flags: WriteArray(w, 7, flags.Length, () => { foreach (bool flag in flags) w.Write(flag ? (byte)1 : (byte)0); }); break;
            case int[] ints: WriteArray(w, 5, ints.Length, () => { foreach (int v in ints) w.Write(v); }); break;
            case uint[] uints: WriteArray(w, 4, uints.Length, () => { foreach (uint v in uints) w.Write(v); }); break;
            case float[] floats: WriteArray(w, 6, floats.Length, () => { foreach (float v in floats) w.Write(v); }); break;
            case ulong ul: w.Write((uint)10); w.Write(ul); break;
            case long l: w.Write((uint)11); w.Write(l); break;
            case double d: w.Write((uint)12); w.Write(d); break;
            default:
                throw new ArgumentException($"Unsupported metadata value type: {value.GetType()}");
        }
    }

    private static void WriteArray(BinaryWriter w, uint elementType, int count, Action writeElements)
    {
        w.Write((uint)9);
        w.Write(elementType);
        w.Write((ulong)count);
        writeElements();
    }

    /// <summary>Writes one tensor's descriptor. Dimensions are emitted in ggml <c>ne</c> order — fastest-varying axis
    /// first, the reverse of the engine's — which is what every other GGUF tool writes and reads.</summary>
    /// <remarks>This used to emit the engine's order verbatim, which made our output self-consistent and wrong for
    /// everyone else: llama.cpp and ComfyUI-GGUF both read <c>ne</c>, and our own read path applies
    /// <see cref="GgufModelLoader.RelabelRank2ToPyTorchOrder"/>, so a file we wrote came back with every matrix
    /// transposed and the first GEMM derived a degenerate M.</remarks>
    private static void WriteTensorInfo(BinaryWriter w, TensorEntry t)
    {
        WriteString(w, t.Name);
        int rank = t.Shape.Rank;
        w.Write((uint)rank);
        for (int i = rank - 1; i >= 0; i--)
        {
            w.Write((ulong)t.Shape[i]);
        }
        w.Write(t.GgufTypeId);
        w.Write((ulong)t.RelativeOffset);
    }

    private static unsafe void WriteTensorData(BinaryWriter w, Tensor tensor)
    {
        long byteCount = tensor.DType.ComputeByteCount(tensor.Shape.ElementCount);
        byte* data = (byte*)tensor.DataPointer;
        // A span is limited to int.MaxValue bytes; a large embedding table or stacked expert tensor exceeds that.
        for (long done = 0; done < byteCount;)
        {
            int chunk = (int)Math.Min(byteCount - done, 1L << 30);
            w.Write(new ReadOnlySpan<byte>(data + done, chunk));
            done += chunk;
        }
    }

    private static long AlignUp(long value, long alignment) => (value + alignment - 1) & ~(alignment - 1);

    /// <summary>Reverse of <see cref="GgufLoader.MapGgufType"/>. Maps HartsyInference DType → ggml type ID per `enum ggml_type` in ggml.h.</summary>
    public static uint MapDTypeToGgufId(DType dtype)
    {
        if (dtype == DType.F32) return 0;
        if (dtype == DType.F16) return 1;
        if (dtype == DType.Q4_0) return 2;
        if (dtype == DType.Q4_1) return 3;
        if (dtype == DType.Q5_0) return 6;
        if (dtype == DType.Q5_1) return 7;
        if (dtype == DType.Q8_0) return 8;
        if (dtype == DType.Q8_1) return 9;
        if (dtype == DType.Q2_K) return 10;
        if (dtype == DType.Q3_K) return 11;
        if (dtype == DType.Q4_K) return 12;
        if (dtype == DType.Q5_K) return 13;
        if (dtype == DType.Q6_K) return 14;
        if (dtype == DType.Q8_K) return 15;
        if (dtype == DType.IQ2_XXS) return 16;
        if (dtype == DType.IQ2_XS) return 17;
        if (dtype == DType.IQ3_XXS) return 18;
        if (dtype == DType.IQ1_S) return 19;
        if (dtype == DType.IQ4_NL) return 20;
        if (dtype == DType.IQ3_S) return 21;
        if (dtype == DType.IQ2_S) return 22;
        if (dtype == DType.IQ4_XS) return 23;
        if (dtype == DType.IQ1_M) return 29;
        if (dtype == DType.BF16) return 30;
        if (dtype == DType.TQ1_0) return 34;
        if (dtype == DType.TQ2_0) return 35;
        if (dtype == DType.MXFP4) return 39;
        if (dtype == DType.Q1_0) return 41;
        if (dtype == DType.Q2_0) return 42;
        throw new ArgumentException($"DType {dtype} has no canonical ggml type ID.", nameof(dtype));
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _tensors.Clear();
        _metadata.Clear();
    }
}
