using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.Tflite;

/// <summary>A read-only TFLite (LiteRT) flatbuffer model: operator codes, subgraphs with tensors and operators,
/// buffers, signatures and metadata. Constants are returned as views of the memory-mapped file, never copied. This
/// reads the graph and its constants only; it does not execute anything. Every malformed file is refused with
/// <see cref="InvalidDataException"/>; files that use features the reader does not resolve (external buffers) with
/// <see cref="NotSupportedException"/>.</summary>
public sealed unsafe class TfliteModel : IDisposable
{
    private const int MinimumLength = 8;

    /// <summary>The highest tensor rank the reader accepts; TFLite kernels support far fewer dimensions.</summary>
    public const int MaxRank = 32;

    /// <summary>The <c>BuiltinOptions</c> union type of <c>WhileOptions</c>.</summary>
    public const byte WhileOptionsType = 93;

    private const int WhileCondField = 0, WhileBodyField = 1;

    // Field ids from the LiteRT schema.fbs; a union takes two ids (type, then value).
    private const int ModelVersion = 0, ModelOperatorCodes = 1, ModelSubgraphs = 2, ModelDescription = 3;
    private const int ModelBuffers = 4, ModelMetadata = 6, ModelSignatureDefs = 7, ModelExternalBuffers = 9;
    private const int CodeDeprecatedBuiltin = 0, CodeCustom = 1, CodeVersion = 2, CodeBuiltin = 3;
    private const int SubgraphTensors = 0, SubgraphInputs = 1, SubgraphOutputs = 2, SubgraphOperators = 3;
    private const int SubgraphName = 4;
    private const int TensorShape = 0, TensorType = 1, TensorBuffer = 2, TensorName = 3, TensorQuantization = 4;
    private const int TensorIsVariable = 5, TensorShapeSignature = 7, TensorHasRank = 8, TensorExternalBuffer = 10;
    private const int QuantScale = 2, QuantZeroPoint = 3, QuantDimension = 6;
    private const int OpOpcodeIndex = 0, OpInputs = 1, OpOutputs = 2, OpOptionsType = 3, OpOptions = 4;
    private const int OpIntermediates = 8, OpOptions2Type = 11, OpOptions2 = 12;
    private const int BufferData = 0, BufferOffset = 1, BufferSize = 2;
    private const int MetadataName = 0, MetadataBuffer = 1;
    private const int SignatureInputs = 0, SignatureOutputs = 1, SignatureKey = 2, SignatureSubgraph = 4;
    private const int TensorMapName = 0, TensorMapIndex = 1;

    private MmapHandle? _mapping;
    private byte[]? _pinnedBytes;
    private int _disposed;
    private readonly FlatBufferView _view;

    private TfliteModel(MmapHandle? mapping, byte[]? pinnedBytes, FlatBufferView view, string? filePath)
    {
        _mapping = mapping;
        _pinnedBytes = pinnedBytes;
        _view = view;
        FilePath = filePath;
        try
        {
            long root = ReadHeader(view);
            SchemaVersion = view.ReadUInt32Field(root, ModelVersion, 0);
            Description = view.ReadStringField(root, ModelDescription);
            if (view.ReadVectorField(root, ModelExternalBuffers, 4).Count > 0)
            {
                throw new NotSupportedException(
                    "This TFLite file keeps constants in external buffer groups, which this reader does not resolve.");
            }
            Buffers = ReadBuffers(view, root);
            OperatorCodes = ReadOperatorCodes(view, root);
            Metadata = ReadMetadata(view, root, Buffers.Count);
            Subgraphs = ReadSubgraphs(root);
            Signatures = ReadSignatures(view, root, Subgraphs);
            view.SealBudget();
        }
        catch (OverflowException e)
        {
            throw new InvalidDataException("A size in the TFLite file overflows; the file is corrupt.", e);
        }
    }

    /// <summary>The mapped file, or null for a model parsed from memory.</summary>
    public string? FilePath { get; }

    /// <summary>File length in bytes.</summary>
    public long ByteLength => _view.Length;

    /// <summary>The schema version the converter wrote (3 for current files).</summary>
    public uint SchemaVersion { get; }

    /// <summary>The converter's description string, or null.</summary>
    public string? Description { get; }

    /// <summary>The operator-code table that operators index.</summary>
    public IReadOnlyList<TfliteOperatorCode> OperatorCodes { get; }

    /// <summary>Subgraphs; 0 is the main graph, others are control-flow bodies.</summary>
    public IReadOnlyList<TfliteSubgraph> Subgraphs { get; }

    /// <summary>Buffer locations; buffer 0 is the empty sentinel.</summary>
    public IReadOnlyList<TfliteBuffer> Buffers { get; }

    /// <summary>Signatures, empty when the converter wrote none.</summary>
    public IReadOnlyList<TfliteSignature> Signatures { get; }

    /// <summary>Named metadata entries.</summary>
    public IReadOnlyList<TfliteMetadata> Metadata { get; }

    internal FlatBufferView View
    {
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return _view;
        }
    }

    /// <summary>Memory-maps and parses a <c>.tflite</c> file.</summary>
    /// <exception cref="InvalidDataException">The file is not a TFLite flatbuffer or is truncated.</exception>
    public static TfliteModel Open(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        using (FileStream probe = new(path, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            // An empty file cannot be memory-mapped; refuse it as the too-short file it is.
            if (probe.Length < MinimumLength)
            {
                throw new InvalidDataException($"'{path}' is {probe.Length} bytes, too short to be a TFLite model.");
            }
        }
        MmapHandle mapping = MmapHandle.OpenRead(path);
        try
        {
            FlatBufferView view = new(mapping.BasePointer, mapping.ByteLength);
            return new TfliteModel(mapping, null, view, path);
        }
        catch
        {
            mapping.Dispose();
            throw;
        }
    }

    /// <summary>Parses a TFLite flatbuffer held in memory; the bytes are copied once into a pinned array.</summary>
    /// <exception cref="InvalidDataException">The bytes are not a TFLite flatbuffer or are truncated.</exception>
    public static TfliteModel Parse(ReadOnlySpan<byte> bytes)
    {
        byte[] pinned = GC.AllocateUninitializedArray<byte>(bytes.Length, pinned: true);
        bytes.CopyTo(pinned);
        byte* pointer = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(pinned));
        return new TfliteModel(null, pinned, new FlatBufferView(pointer, pinned.Length), null);
    }

    /// <summary>Returns a borrowed view of one buffer's bytes; empty for a buffer without data.</summary>
    /// <exception cref="NotSupportedException">The buffer is larger than one span can address (2 GB); use
    /// <see cref="GetConstantTensor"/>, which does not go through a span.</exception>
    public ReadOnlySpan<byte> GetBufferBytes(int bufferIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bufferIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(bufferIndex, Buffers.Count);
        return SpanOf(Buffers[bufferIndex]);
    }

    /// <summary>Whether the tensor is a constant: its buffer holds data, or, for a tensor with no elements, its buffer
    /// declares an (empty) data field. Buffer 0 is the sentinel and never makes a constant.</summary>
    public bool HasConstantData(TfliteTensor tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        TfliteBuffer buffer = Buffers[tensor.BufferIndex];
        return buffer.Length > 0 || (tensor.BufferIndex != 0 && buffer.HasDataField && tensor.ElementCount == 0);
    }

    /// <summary>Returns a borrowed view of a constant tensor's bytes, checked against its type and shape.</summary>
    /// <exception cref="InvalidDataException">The tensor has no data, a negative dimension, or a data length that
    /// does not match its shape.</exception>
    /// <exception cref="NotSupportedException">The data is over 2 GB; use <see cref="GetConstantTensor"/>.</exception>
    public ReadOnlySpan<byte> GetConstantBytes(TfliteTensor tensor) => SpanOf(CheckConstant(tensor));

    /// <summary>Returns a borrowed, typed view of a constant tensor; <typeparamref name="T"/> must have the tensor's
    /// element size.</summary>
    public ReadOnlySpan<T> GetConstant<T>(TfliteTensor tensor) where T : unmanaged
    {
        ReadOnlySpan<byte> bytes = GetConstantBytes(tensor);
        int bits = tensor.Type.GetElementBits();
        if (bits != sizeof(T) * 8)
        {
            throw new InvalidOperationException(
                $"Tensor {tensor} has {bits}-bit elements; {typeof(T).Name} has {sizeof(T) * 8}.");
        }
        return MemoryMarshal.Cast<byte, T>(bytes);
    }

    /// <summary>Returns a constant as an engine tensor that borrows the mapped bytes, with the file's shape (a scalar
    /// as shape <c>[1]</c>); it must not be written. As with the safetensors and GGUF loaders, the tensor roots the
    /// memory mapping itself (and registers its file extent), so the garbage collector cannot unmap it and backends
    /// recognise it as a mapped view; an explicit <see cref="Dispose"/> still unmaps it: do not dispose the model
    /// while its tensors are in use. A model parsed from memory roots its pinned copy instead. Constants over 2 GB are
    /// served too, since this does not go through a span.</summary>
    /// <exception cref="NotSupportedException">The element type has no engine dtype, or the rank is above
    /// <see cref="HartsyInference.Core.Tensors.TensorShape.MaxRank"/>.</exception>
    /// <exception cref="InvalidDataException">The constant is malformed (see <see cref="GetConstantBytes"/>), has no
    /// elements, or is not aligned to its element size.</exception>
    public Tensor GetConstantTensor(TfliteTensor tensor)
    {
        TfliteBuffer buffer = CheckConstant(tensor);
        if (buffer.Length == 0)
        {
            throw new InvalidDataException($"Tensor {tensor} has no elements, which an engine tensor cannot hold.");
        }
        DType dtype = tensor.Type switch
        {
            TfliteTensorType.Float32 => DType.F32,
            TfliteTensorType.Float16 => DType.F16,
            TfliteTensorType.BFloat16 => DType.BF16,
            TfliteTensorType.Int32 => DType.I32,
            TfliteTensorType.Int64 => DType.I64,
            TfliteTensorType.Int16 => DType.I16,
            TfliteTensorType.Int8 => DType.I8,
            TfliteTensorType.UInt8 => DType.U8,
            _ => throw new NotSupportedException($"Tensor {tensor} has type {tensor.Type}, which has no engine dtype.")
        };
        byte* pointer = View.Pointer(buffer.Offset, buffer.Length);
        if ((nuint)pointer % (nuint)dtype.SizeInBytes != 0)
        {
            throw new InvalidDataException($"Tensor {tensor} starts at a byte not aligned to its "
                + $"{dtype.SizeInBytes}-byte elements.");
        }
        if (tensor.Shape.Count > HartsyInference.Core.Tensors.TensorShape.MaxRank)
        {
            throw new NotSupportedException($"Tensor {tensor} has rank {tensor.Shape.Count}; engine tensors support "
                + $"at most {HartsyInference.Core.Tensors.TensorShape.MaxRank}.");
        }
        long[] dims = tensor.Shape.Count == 0 ? [1] : [.. tensor.Shape.Select(d => (long)d)];
        Tensor view = new(pointer, new TensorShape(dims), dtype);
        MmapHandle? mapping = Volatile.Read(ref _mapping);
        if (mapping is not null)
        {
            view.SetKeepAlive(mapping);
            TensorFileExtents.Register(view, mapping, buffer.Offset);
        }
        else
        {
            view.SetKeepAlive(_pinnedBytes!);
        }
        return view;
    }

    /// <summary>The condition and body subgraph indices of a WHILE operator, checked against this model.</summary>
    /// <exception cref="ArgumentException">The operator is not a WHILE with <c>WhileOptions</c>.</exception>
    /// <exception cref="InvalidDataException">An index is outside the subgraph table, or names subgraph 0.</exception>
    public (int Condition, int Body) GetWhileSubgraphs(TfliteOperator op)
    {
        ArgumentNullException.ThrowIfNull(op);
        if (op.BuiltinCode != TfliteBuiltinOperator.While || op.BuiltinOptions.UnionType != WhileOptionsType
            || !op.BuiltinOptions.IsPresent)
        {
            throw new ArgumentException($"Operator {op} is not a WHILE with WhileOptions.", nameof(op));
        }
        int condition = op.BuiltinOptions.GetInt32(WhileCondField);
        int body = op.BuiltinOptions.GetInt32(WhileBodyField);
        foreach (int index in (ReadOnlySpan<int>)[condition, body])
        {
            if (index <= 0 || index >= Subgraphs.Count)
            {
                throw new InvalidDataException($"WHILE operator {op} names subgraph {index}, outside 1.."
                    + $"{Subgraphs.Count - 1}.");
            }
        }
        return (condition, body);
    }

    /// <summary>The largest constant whose bytes the structure fingerprint includes: scalars and short vectors such as
    /// caps, epsilons and scales, which a loader may hard-code.</summary>
    public const int FingerprintedValueBytes = 16;

    /// <summary>A sha256 digest of the graph structure, for loaders that map weights by graph position: per
    /// subgraph its inputs and outputs, and per operator its builtin code, custom name, version, input and output
    /// tensor indices, the type and shape of each constant input (and its bytes when at most
    /// <see cref="FingerprintedValueBytes"/>), and its options (union type and raw field bytes). Larger constant
    /// values and tensor names are left out. A file re-exported with another layout, wiring or small constant gives
    /// another digest; so may a re-serialization of the same graph, since option fields are hashed as stored. The
    /// cost is linear in the graph size.</summary>
    /// <exception cref="InvalidDataException">An options table declares more than
    /// <see cref="FlatBufferView.MaxRawFields"/> fields.</exception>
    public string ComputeStructureFingerprint()
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        StringBuilder text = new();
        foreach (TfliteSubgraph subgraph in Subgraphs)
        {
            text.Append('#').Append(Invariant(subgraph.Index)).Append(" in ").Append(Join(subgraph.Inputs))
                .Append(" out ").Append(Join(subgraph.Outputs)).Append('\n');
            Flush(hash, text);
            foreach (TfliteOperator op in subgraph.Operators)
            {
                text.Append(Invariant((int)op.BuiltinCode)).Append('/').Append(op.Code.CustomCode ?? string.Empty)
                    .Append('/').Append(Invariant(op.Code.Version)).Append(" in ").Append(Join(op.Inputs))
                    .Append(" out ").Append(Join(op.Outputs)).Append(" const");
                foreach (int input in op.Inputs)
                {
                    text.Append('|');
                    if (input < 0 || !HasConstantData(subgraph.Tensors[input]))
                    {
                        text.Append('-');
                        continue;
                    }
                    TfliteTensor constant = subgraph.Tensors[input];
                    text.Append(Invariant((int)constant.Type)).Append(':').Append(Join(constant.Shape));
                    TfliteBuffer buffer = Buffers[constant.BufferIndex];
                    if (buffer.Length <= FingerprintedValueBytes)
                    {
                        text.Append('=').Append(Convert.ToHexString(SpanOf(buffer)));
                    }
                }
                AppendOptions(hash, text, op.BuiltinOptions);
                AppendOptions(hash, text, op.BuiltinOptions2);
                text.Append('\n');
                Flush(hash, text);
            }
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>Releases the mapping. Spans and tensors returned earlier point into it and must not be used
    /// afterwards; tensors keep the mapping from being collected, not from being disposed (the safetensors and GGUF
    /// loaders have the same contract).</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        Interlocked.Exchange(ref _mapping, null)?.Dispose();
        _pinnedBytes = null;
    }

    private static void AppendOptions(IncrementalHash hash, StringBuilder text, TfliteOptions options)
    {
        text.Append(" opt ").Append(Invariant(options.UnionType)).Append(':');
        Flush(hash, text);
        options.HashRawFields(hash);
    }

    private static void Flush(IncrementalHash hash, StringBuilder text)
    {
        hash.AppendData(Encoding.UTF8.GetBytes(text.ToString()));
        text.Clear();
    }

    private ReadOnlySpan<byte> SpanOf(TfliteBuffer buffer)
    {
        if (buffer.Length > int.MaxValue)
        {
            throw new NotSupportedException($"A {buffer.Length}-byte buffer is larger than one span can address; read "
                + "it with GetConstantTensor.");
        }
        return buffer.Length == 0 ? [] : View.Slice(buffer.Offset, buffer.Length);
    }

    private static string Invariant(int value) => value.ToString(CultureInfo.InvariantCulture);

    private static string Join(IReadOnlyList<int> values) =>
        string.Join(',', values.Select(v => v.ToString(CultureInfo.InvariantCulture)));

    /// <summary>Checks a constant tensor against its buffer: present, no negative dimension, and exactly the bytes
    /// its shape and type need, computed so that a huge shape cannot wrap around.</summary>
    private TfliteBuffer CheckConstant(TfliteTensor tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!HasConstantData(tensor))
        {
            throw new InvalidDataException($"Tensor {tensor} has no constant data.");
        }
        TfliteBuffer buffer = Buffers[tensor.BufferIndex];
        long elements = tensor.ElementCount;
        if (elements < 0)
        {
            throw new InvalidDataException($"Tensor {tensor} has a negative or overflowing shape.");
        }
        int bits = tensor.Type.GetElementBits();
        if (bits > 0)
        {
            // Compare against what the buffer could hold before multiplying, so elements * bits cannot overflow.
            long maxElements = buffer.Length * 8L / bits;
            long expected = elements <= maxElements ? checked(((elements * bits) + 7) / 8) : -1;
            if (expected != buffer.Length)
            {
                throw new InvalidDataException($"Tensor {tensor} holds {buffer.Length} bytes, which does not match "
                    + $"{elements} elements of {bits} bits.");
            }
        }
        return buffer;
    }

    private static long ReadHeader(FlatBufferView view)
    {
        if (view.Length < MinimumLength)
        {
            throw new InvalidDataException($"A {view.Length}-byte file is too short to be a TFLite model.");
        }
        ReadOnlySpan<byte> identifier = view.Slice(4, 4);
        if (!identifier.SequenceEqual("TFL3"u8))
        {
            throw new InvalidDataException("The file identifier is not 'TFL3'; this is not a TFLite flatbuffer.");
        }
        return view.Follow(0);
    }

    private static TfliteBuffer[] ReadBuffers(FlatBufferView view, long root)
    {
        long[] tables = view.ReadTableVectorField(root, ModelBuffers);
        TfliteBuffer[] buffers = new TfliteBuffer[tables.Length];
        for (int i = 0; i < tables.Length; i++)
        {
            ulong offset = view.ReadUInt64Field(tables[i], BufferOffset, 0);
            if (offset > 1)
            {
                ulong size = view.ReadUInt64Field(tables[i], BufferSize, 0);
                if (offset > (ulong)view.Length || size > (ulong)view.Length - offset)
                {
                    throw new InvalidDataException($"Buffer {i} spans {size} bytes at offset {offset}, past the end "
                        + $"of the {view.Length}-byte file.");
                }
                buffers[i] = new TfliteBuffer((long)offset, (long)size, true, true);
                continue;
            }
            bool hasData = view.FieldPosition(tables[i], BufferData) >= 0;
            (long start, int count) = view.ReadVectorField(tables[i], BufferData, 1);
            buffers[i] = new TfliteBuffer(count == 0 ? 0 : start, count, false, hasData);
        }
        return buffers;
    }

    private static TfliteOperatorCode[] ReadOperatorCodes(FlatBufferView view, long root)
    {
        long[] tables = view.ReadTableVectorField(root, ModelOperatorCodes);
        TfliteOperatorCode[] codes = new TfliteOperatorCode[tables.Length];
        for (int i = 0; i < tables.Length; i++)
        {
            int deprecated = (sbyte)view.ReadByteField(tables[i], CodeDeprecatedBuiltin, 0);
            int builtin = view.ReadInt32Field(tables[i], CodeBuiltin, 0);
            // 127 in the byte field means "the real code is in the int32 field"; it is never an operator itself.
            if (Math.Max(deprecated, builtin) == (int)TfliteBuiltinOperator.PlaceholderForGreaterOpCodes)
            {
                throw new InvalidDataException($"Operator code {i} defers to the extended builtin field, which does "
                    + "not name an operator.");
            }
            codes[i] = new TfliteOperatorCode((TfliteBuiltinOperator)Math.Max(deprecated, builtin),
                view.ReadStringField(tables[i], CodeCustom), view.ReadInt32Field(tables[i], CodeVersion, 1));
        }
        return codes;
    }

    private static TfliteMetadata[] ReadMetadata(FlatBufferView view, long root, int bufferCount)
    {
        long[] tables = view.ReadTableVectorField(root, ModelMetadata);
        TfliteMetadata[] metadata = new TfliteMetadata[tables.Length];
        for (int i = 0; i < tables.Length; i++)
        {
            int buffer = CheckIndex(view.ReadUInt32Field(tables[i], MetadataBuffer, 0), bufferCount, "metadata buffer");
            metadata[i] = new TfliteMetadata(view.ReadStringField(tables[i], MetadataName) ?? string.Empty, buffer);
        }
        return metadata;
    }

    private TfliteSubgraph[] ReadSubgraphs(long root)
    {
        long[] tables = _view.ReadTableVectorField(root, ModelSubgraphs);
        TfliteSubgraph[] subgraphs = new TfliteSubgraph[tables.Length];
        for (int s = 0; s < tables.Length; s++)
        {
            TfliteTensor[] tensors = ReadTensors(_view, tables[s], Buffers.Count);
            int[] inputs = CheckTensorIndices(_view.ReadInt32VectorField(tables[s], SubgraphInputs), tensors.Length,
                allowOmitted: false);
            int[] outputs = CheckTensorIndices(_view.ReadInt32VectorField(tables[s], SubgraphOutputs), tensors.Length,
                allowOmitted: false);
            long[] operatorTables = _view.ReadTableVectorField(tables[s], SubgraphOperators);
            TfliteOperator[] operators = new TfliteOperator[operatorTables.Length];
            for (int o = 0; o < operatorTables.Length; o++)
            {
                operators[o] = ReadOperator(o, operatorTables[o], tensors.Length);
            }
            string name = _view.ReadStringField(tables[s], SubgraphName) ?? string.Empty;
            subgraphs[s] = new TfliteSubgraph(s, name, tensors, inputs, outputs, operators);
        }
        return subgraphs;
    }

    private static TfliteTensor[] ReadTensors(FlatBufferView view, long subgraph, int bufferCount)
    {
        long[] tables = view.ReadTableVectorField(subgraph, SubgraphTensors);
        TfliteTensor[] tensors = new TfliteTensor[tables.Length];
        for (int t = 0; t < tables.Length; t++)
        {
            long table = tables[t];
            if (view.ReadUInt32Field(table, TensorExternalBuffer, 0) != 0)
            {
                throw new NotSupportedException($"Tensor {t} keeps its data in an external buffer, which this reader "
                    + "does not resolve.");
            }
            TfliteQuantization? quantization = null;
            long quantTable = view.ReadTableField(table, TensorQuantization);
            if (quantTable >= 0)
            {
                float[] scales = view.ReadSingleVectorField(quantTable, QuantScale);
                if (scales.Length > 0)
                {
                    quantization = new TfliteQuantization(scales, view.ReadInt64VectorField(quantTable, QuantZeroPoint),
                        view.ReadInt32Field(quantTable, QuantDimension, 0));
                }
            }
            tensors[t] = new TfliteTensor(t, view.ReadStringField(table, TensorName) ?? string.Empty,
                (TfliteTensorType)view.ReadByteField(table, TensorType, 0),
                view.ReadInt32VectorField(table, TensorShape, MaxRank),
                view.ReadInt32VectorField(table, TensorShapeSignature, MaxRank),
                CheckIndex(view.ReadUInt32Field(table, TensorBuffer, 0), bufferCount, "tensor buffer"),
                view.ReadBoolField(table, TensorIsVariable, false), view.ReadBoolField(table, TensorHasRank, false),
                quantization);
        }
        return tensors;
    }

    private TfliteOperator ReadOperator(int index, long table, int tensorCount)
    {
        int code = CheckIndex(_view.ReadUInt32Field(table, OpOpcodeIndex, 0), OperatorCodes.Count, "operator code");
        TfliteOptions options = new(this, _view.ReadByteField(table, OpOptionsType, 0),
            _view.ReadTableField(table, OpOptions));
        TfliteOptions options2 = new(this, _view.ReadByteField(table, OpOptions2Type, 0),
            _view.ReadTableField(table, OpOptions2));
        return new TfliteOperator(index, OperatorCodes[code],
            CheckTensorIndices(_view.ReadInt32VectorField(table, OpInputs), tensorCount, allowOmitted: true),
            CheckTensorIndices(_view.ReadInt32VectorField(table, OpOutputs), tensorCount, allowOmitted: true),
            CheckTensorIndices(_view.ReadInt32VectorField(table, OpIntermediates), tensorCount, allowOmitted: false),
            options, options2);
    }

    private static TfliteSignature[] ReadSignatures(FlatBufferView view, long root,
        IReadOnlyList<TfliteSubgraph> subgraphs)
    {
        long[] tables = view.ReadTableVectorField(root, ModelSignatureDefs);
        TfliteSignature[] signatures = new TfliteSignature[tables.Length];
        for (int i = 0; i < tables.Length; i++)
        {
            int subgraph = CheckIndex(view.ReadUInt32Field(tables[i], SignatureSubgraph, 0), subgraphs.Count,
                "signature subgraph");
            int tensorCount = subgraphs[subgraph].Tensors.Count;
            signatures[i] = new TfliteSignature(view.ReadStringField(tables[i], SignatureKey) ?? string.Empty, subgraph,
                ReadTensorMaps(view, tables[i], SignatureInputs, tensorCount),
                ReadTensorMaps(view, tables[i], SignatureOutputs, tensorCount));
        }
        return signatures;
    }

    private static TfliteSignatureTensor[] ReadTensorMaps(FlatBufferView view, long signature, int field,
        int tensorCount)
    {
        long[] tables = view.ReadTableVectorField(signature, field);
        TfliteSignatureTensor[] maps = new TfliteSignatureTensor[tables.Length];
        for (int i = 0; i < tables.Length; i++)
        {
            maps[i] = new TfliteSignatureTensor(view.ReadStringField(tables[i], TensorMapName) ?? string.Empty,
                CheckIndex(view.ReadUInt32Field(tables[i], TensorMapIndex, 0), tensorCount, "signature tensor"));
        }
        return maps;
    }

    /// <summary>Checks tensor indices; -1 (an omitted optional tensor) is allowed only on operator inputs and
    /// outputs.</summary>
    private static int[] CheckTensorIndices(int[] indices, int tensorCount, bool allowOmitted)
    {
        int lowest = allowOmitted ? -1 : 0;
        foreach (int index in indices)
        {
            if (index < lowest || index >= tensorCount)
            {
                throw new InvalidDataException($"Tensor index {index} is outside a subgraph of {tensorCount} tensors.");
            }
        }
        return indices;
    }

    private static int CheckIndex(uint index, int count, string what)
    {
        if (index >= (uint)count)
        {
            throw new InvalidDataException($"The {what} index {index} is outside a table of {count} entries.");
        }
        return (int)index;
    }
}
