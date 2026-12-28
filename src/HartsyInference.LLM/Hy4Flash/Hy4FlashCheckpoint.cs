using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.IO;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Hy4Flash;

/// <summary>Hy4 Flash weight source for dense weights, block-scaled e4m3 and Hy4.1 packed INT4 expert stacks.</summary>
/// <remarks>The host reference reads entire stacks on tiny checkpoints. <see cref="ReadExpert"/> reads a single matrix and
/// its scales by byte range. Embeddings and Engram tables remain mapped for row access.</remarks>
public sealed class Hy4FlashCheckpoint : IModelWeightSource, IDisposable
{
    private readonly ShardedSafeTensorSet _set;
    private int _disposed;

    private Hy4FlashCheckpoint(Hy4FlashConfig config, ShardedSafeTensorSet set)
    {
        Config = config;
        _set = set;
    }

    /// <summary>The config read from the directory's <c>config.json</c>.</summary>
    public Hy4FlashConfig Config { get; }

    /// <summary>Whether the host model reads one layer, one selected expert and one head tile at a time.</summary>
    internal bool Streaming => StreamingProfile is not null;

    /// <summary>The inventory validated on the opened shard set, reused for later calls.</summary>
    internal Hy4FlashStreamingProfile? StreamingProfile { get; private set; }

    /// <summary>Switches this source to streamed reads after checking its headers against the load budget.</summary>
    internal void EnableStreaming(int maxTokens, long budgetBytes)
    {
        Hy4FlashStreamingProfile profile = Hy4FlashStreamingProfile.Inspect(this, maxTokens);
        if (profile.WorkingSetBytes > budgetBytes)
            throw new InvalidOperationException($"Hy4 Flash needs {profile.WorkingSetBytes} bytes, above the {budgetBytes} byte budget.");
        StreamingProfile = profile;
    }

    /// <summary>The shard set the tensors are read from.</summary>
    internal ShardedSafeTensorSet Set => _set;

    /// <summary>Opens a single <c>.safetensors</c> file, the indexed shards or a legacy unindexed file set.
    /// An index alongside the consolidated file must describe that same file.</summary>
    /// <exception cref="FileNotFoundException">No <c>config.json</c>.</exception>
    public static Hy4FlashCheckpoint Open(string directory)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        Hy4FlashConfig config = Hy4FlashConfig.Load(Path.Combine(directory, "config.json"));
        // Only the embedding and Engram tables are mapped, and they are read by row; everything else is pread.
        ShardSetOptions options = new() { AdviseRandom = true };
        string[] files = Directory.GetFiles(directory, "*.safetensors");
        bool indexed = File.Exists(Path.Combine(directory, HfCheckpointDirectory.IndexFileName));
        ShardedSafeTensorSet set = indexed
            ? ShardedSafeTensorSet.OpenIndex(directory, options)
            : ShardedSafeTensorSet.OpenFiles([.. files.Order(StringComparer.Ordinal)], options);
        try
        {
            if (indexed)
            {
                HashSet<string> selected = new(set.Shards.Select(shard => shard.FileName), CaseInsensitivePath.PathComparer);
                if (files.Any(path => !selected.Contains(Path.GetFileName(path))))
                    throw new HartsyInferenceException($"Hy4 Flash found weights outside the index in '{directory}'. "
                        + "Keep the consolidated file and the original shards in separate directories.");
            }
            if (set.Shards.Count == 1)
            {
                // Validation already ruled out overlapping extents. Without an index total, also catch gaps and trailing data.
                SafeTensorHeader header = set.Shards[0].Header;
                if (set.TotalTensorBytes != header.FileLength - header.DataStart)
                    throw new HartsyInferenceException($"The tensors in '{set.Shards[0].FileName}' do not cover the full Hy4 Flash payload.");
            }
            return new Hy4FlashCheckpoint(config, set);
        }
        catch
        {
            set.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public IEnumerable<string> Names
    {
        get
        {
            foreach (string key in _set.Inventory.Keys)
            {
                if (Hy4FlashWeightMap.IsCompanion(Config, key)) continue;
                yield return Config.IsMixedInt4 && Hy4FlashWeightMap.Classify(key) == Hy4FlashWeightClass.RoutedExperts
                    && key.EndsWith(Hy4FlashWeightMap.PackedSuffix, StringComparison.Ordinal)
                    ? key[..^Hy4FlashWeightMap.PackedSuffix.Length] : key;
            }
        }
    }

    /// <summary>Reads one owned F32 matrix from a routed gate/up or down stack without materializing any other expert.</summary>
    /// <param name="name">Logical projection name, for example <c>model.layers.1.mlp.experts.gate_up_proj</c>.</param>
    /// <param name="expert">Zero-based expert within the stored stack.</param>
    public Tensor ReadExpert(string name, int expert)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegative(expert);
        if (Hy4FlashWeightMap.Classify(name) != Hy4FlashWeightClass.RoutedExperts)
            throw new ArgumentException("Expected a routed expert stack.", nameof(name));
        return ReadStack(name, expert);
    }

    /// <summary>Reject malformed packed stacks at model load, before any routing decision.</summary>
    internal void RequirePackedStack(string name, int experts, int rows, int columns)
    {
        string key = Hy4FlashWeightMap.StoredKey(Config, name);
        if (!_set.Inventory.TryGetValue(key, out TensorLocation? weight) || weight.DType != DType.I32
            || columns % Hy4FlashWeightMap.ValuesPerWord != 0
            || weight.Shape != new TensorShape(experts, rows, columns / Hy4FlashWeightMap.ValuesPerWord))
            throw new InvalidDataException($"Expected packed I32 '{key}' for [{experts}, {rows}, {columns}].");
        PackedScales(Hy4FlashWeightMap.ScaleKey(Config, name), weight.Shape, columns);
    }

    private TensorLocation PackedScales(string scaleKey, TensorShape shape, long columns)
    {
        const int group = Hy4FlashWeightMap.GroupSize;
        TensorShape grid = new(shape[0], shape[1], (columns + group - 1) / group);
        if (!_set.Inventory.TryGetValue(scaleKey, out TensorLocation? scales) || scales.DType != DType.BF16 || scales.Shape != grid)
            throw new InvalidDataException($"Expected BF16 scales '{scaleKey}' of shape {grid}.");
        return scales;
    }

    private Tensor ReadStack(string name, int? expert)
    {
        string key = Hy4FlashWeightMap.StoredKey(Config, name);
        if (!_set.Inventory.TryGetValue(key, out TensorLocation? weight))
            throw new KeyNotFoundException($"The Hy4 Flash checkpoint has no expert stack '{key}'.");
        TensorShape shape = weight.Shape;
        if (shape.Rank != 3 || shape[0] < 1 || shape[1] < 1 || shape[2] < 1)
            throw new InvalidDataException($"Expected a stack [experts, rows, columns] for '{key}'.");
        if (expert >= shape[0]) throw new ArgumentOutOfRangeException(nameof(expert));
        long columns = checked(shape[2] * (Config.IsMixedInt4 ? Hy4FlashWeightMap.ValuesPerWord : 1));
        TensorShape result = expert.HasValue ? new(shape[1], columns) : new(shape[0], shape[1], columns);
        if (result.ElementCount > int.MaxValue / sizeof(float))
            throw new InvalidDataException($"'{key}' exceeds the host matrix limit. Use ReadExpert to read one matrix at a time.");
        if (Config.IsMixedInt4)
        {
            if (weight.DType != DType.I32) throw new InvalidDataException($"Expected I32 packed words for '{key}'.");
            string scaleKey = Hy4FlashWeightMap.ScaleKey(Config, name);
            TensorLocation scales = PackedScales(scaleKey, shape, columns);
            using Tensor packed = Slice(key, weight, expert);
            using Tensor scale = Slice(scaleKey, scales, expert);
            using Tensor factors = ProjectionOps.EnsureF32(scale);
            return Unpack(packed.AsReadOnlySpan<int>(), factors.AsReadOnlySpan<float>(), result, (int)columns);
        }
        if (weight.DType == DType.F8E4M3)
        {
            if (!expert.HasValue) return Dequantize(key, weight);
            string scaleKey = Hy4FlashWeightMap.ScaleKey(name);
            if (!_set.Inventory.TryGetValue(scaleKey, out TensorLocation? scale) || scale.Shape.Rank != 3 || scale.Shape[0] != shape[0]
                || (scale.DType != DType.BF16 && scale.DType != DType.F32))
                throw new InvalidDataException($"Expected scale stack '{scaleKey}' for '{key}'.");
            using Tensor codes = Slice(key, weight, expert);
            using Tensor grid = Slice(scaleKey, scale, expert);
            return Fp8BlockF32Codec.Dequantize(codes, grid);
        }
        if (weight.DType == DType.F32) return Slice(key, weight, expert);
        if (weight.DType != DType.BF16) throw new InvalidDataException($"Unexpected dtype {weight.DType} for '{key}'.");
        using Tensor dense = Slice(key, weight, expert);
        return ProjectionOps.EnsureF32(dense);
    }

    private Tensor Slice(string key, TensorLocation location, int? expert)
    {
        TensorShape shape = location.Shape;
        return expert is int index
            ? _set.ReadCopy(key, checked(index * (location.ByteLength / shape[0])), new TensorShape(shape[1], shape[2]))
            : _set.ReadTensor(key);
    }

    private static Tensor Unpack(ReadOnlySpan<int> packed, ReadOnlySpan<float> scales, TensorShape result, int columns)
    {
        const int width = Hy4FlashWeightMap.ValuesPerWord, group = Hy4FlashWeightMap.GroupSize;
        Tensor tensor = new(result, DType.F32);
        try
        {
            Span<float> output = tensor.AsSpan<float>();
            int word = 0, scale = 0, next = 0;
            for (int row = 0; row < output.Length; row += columns)
            {
                for (int start = 0; start < columns; start += group)
                {
                    float factor = scales[scale++];
                    int words = Math.Min(group, columns - start) / width;
                    for (int i = 0; i < words; i++)
                    {
                        // compressed-tensors stores offset-binary codes, least significant nibble first.
                        int bits = packed[word++];
                        for (int j = 0; j < width; j++, bits >>>= 4) output[next++] = ((bits & 15) - 8) * factor;
                    }
                }
            }
            return tensor;
        }
        catch
        {
            tensor.Dispose();
            throw;
        }
    }

    /// <summary>Projects through contiguous F32 or BF16 head rows, never widening the entire vocabulary at once.</summary>
    internal float[] ProjectHead(IBackend backend, ReadOnlySpan<float> hidden, int rows)
    {
        int width = Config.HiddenSize, vocab = Config.VocabSize;
        float[] output = new float[checked(rows * vocab)];
        const string key = "lm_head.weight";
        TensorLocation head = _set.Inventory[key];
        for (int start = 0; start < vocab; start += Hy4FlashStreamingProfile.HeadRows)
        {
            int count = Math.Min(Hy4FlashStreamingProfile.HeadRows, vocab - start);
            long offset = head.DType.ComputeByteCount((long)start * width);
            using Tensor raw = _set.ReadCopy(key, offset, new TensorShape(count, width));
            using Tensor? widened = raw.DType == DType.F32 ? null : ProjectionOps.EnsureF32(raw);
            for (int first = 0; first < rows; first += Hy4FlashStreamingProfile.PrefillRows)
            {
                int n = Math.Min(rows - first, Hy4FlashStreamingProfile.PrefillRows);
                float[] part = HostOps.Project(backend, hidden.Slice(first * width, n * width), n, width, widened ?? raw, count);
                for (int row = 0; row < n; row++) part.AsSpan(row * count, count).CopyTo(output.AsSpan((first + row) * vocab + start));
            }
        }
        return output;
    }

    /// <inheritdoc />
    public Tensor Read(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        if (Streaming && (name == "lm_head.weight" || Hy4FlashWeightMap.Classify(name) == Hy4FlashWeightClass.RoutedExperts))
            throw new InvalidOperationException($"Cannot read the full '{name}' in streaming mode.");
        if (Hy4FlashWeightMap.Classify(name) == Hy4FlashWeightClass.RoutedExperts) return ReadStack(name, null);
        if (!_set.Inventory.TryGetValue(name, out TensorLocation? location))
            throw new KeyNotFoundException($"The Hy4 Flash checkpoint has no tensor '{name}'.");
        if (location.DType == DType.F8E4M3) return Dequantize(name, location);
        if (location.DType == DType.F16)
            throw new InvalidDataException($"Tensor '{name}' is F16; the Hy4 Flash checkpoint stores BF16 and F8 only, so an F16 tensor is refused rather than converted.");
        if (IsLargeTable(name)) return _set.GetTensor(name);
        Tensor t = _set.ReadTensor(name);
        if (t.DType != DType.BF16) return t;
        using (t) return ProjectionOps.EnsureF32(t);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _set.Dispose();
    }

    private static bool IsLargeTable(string name) =>
        name == "model.embed_tokens.weight" || name.Contains(".engram_layer.multi_head_embedding.", StringComparison.Ordinal);

    private unsafe Tensor Dequantize(string name, TensorLocation location)
    {
        string scaleName = Hy4FlashWeightMap.ScaleKey(Config, name);
        if (!_set.Inventory.TryGetValue(scaleName, out TensorLocation? grid) || (grid.DType != DType.BF16 && grid.DType != DType.F32))
            throw new InvalidDataException($"FP8 tensor '{name}' has no scale grid '{scaleName}'.");
        using Tensor scaleTensor = _set.ReadTensor(scaleName);
        if (location.Shape.Rank == 2)
        {
            using Tensor matrix = _set.ReadTensor(name);
            return Fp8BlockF32Codec.Dequantize(matrix, scaleTensor);
        }
        using Tensor? widened = scaleTensor.DType == DType.F32 ? null : ProjectionOps.EnsureF32(scaleTensor);
        Tensor scale = widened ?? scaleTensor;

        long[] dims = new long[location.Shape.Rank];
        for (int i = 0; i < dims.Length; i++) dims[i] = location.Shape[i];
        using Tensor raw = _set.ReadTensor(name);
        ReadOnlySpan<byte> codes = new(raw.DataPointer, checked((int)raw.ElementCount));
        Tensor output = new(new TensorShape(dims), DType.F32);
        try
        {
            DequantizeStack(codes, dims, scale.AsReadOnlySpan<float>(), output.AsSpan<float>());
        }
        catch
        {
            output.Dispose();
            throw;
        }
        return output;
    }

    /// <summary>Decodes a block-scaled e4m3 stack (<c>[lead..., rows, cols]</c>, one scale grid per matrix) into F32, each matrix through <see cref="Fp8BlockF32Codec"/>; the last block row and column may be partial.</summary>
    /// <exception cref="InvalidDataException">The scale grid does not have the size the shape implies.</exception>
    internal static unsafe void DequantizeStack(ReadOnlySpan<byte> codes, ReadOnlySpan<long> shape, ReadOnlySpan<float> scale, Span<float> destination,
        int blockRows = Fp8BlockF32Codec.DefaultBlock, int blockCols = Fp8BlockF32Codec.DefaultBlock)
    {
        if (shape.Length < 2) throw new ArgumentException("An FP8 block-scaled weight has at least two dimensions.", nameof(shape));
        long rows = shape[^2], cols = shape[^1], lead = 1;
        for (int i = 0; i < shape.Length - 2; i++) lead *= shape[i];
        if (codes.Length != lead * rows * cols) throw new ArgumentException($"{codes.Length} codes do not fill shape with {lead * rows * cols} elements.", nameof(codes));
        if (destination.Length != codes.Length) throw new ArgumentException($"The destination holds {destination.Length} values for {codes.Length} codes.", nameof(destination));
        long gridRows = (rows + blockRows - 1) / blockRows, gridCols = (cols + blockCols - 1) / blockCols;
        if (scale.Length != lead * gridRows * gridCols)
            throw new InvalidDataException($"The scale grid holds {scale.Length} values; a [{lead}, {gridRows}, {gridCols}] grid is required.");
        int matrix = checked((int)(rows * cols)), grid = checked((int)(gridRows * gridCols));
        for (long e = 0; e < lead; e++)
        {
            using Tensor weight = new(new TensorShape(rows, cols), DType.F8E4M3);
            codes.Slice(checked((int)e * matrix), matrix).CopyTo(new Span<byte>(weight.DataPointer, matrix));
            using Tensor scales = new(new TensorShape(gridRows, gridCols), DType.F32);
            scale.Slice(checked((int)e * grid), grid).CopyTo(scales.AsSpan<float>());
            using Tensor decoded = Fp8BlockF32Codec.Dequantize(weight, scales, blockRows, blockCols);
            decoded.AsReadOnlySpan<float>().CopyTo(destination.Slice(checked((int)e * matrix), matrix));
        }
    }
}
