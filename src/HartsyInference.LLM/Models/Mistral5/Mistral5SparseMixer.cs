using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>CPU reference for NoPE indexed MQA with bounded native FP8 or F32 key and value storage.</summary>
public sealed class Mistral5SparseMixer : IDisposable
{
    private readonly IBackend _backend;
    private readonly Mistral5Config _config;
    private readonly List<IDisposable> _owned = [];
    private readonly Mistral5Projection _q, _k, _v, _out, _indexQ, _indexK, _indexWeight;
    private readonly Tensor _queryNorm, _queryBias, _keyNorm, _keyBias, _indexCache;
    private readonly Tensor? _keyCache, _valueCache;
    private readonly Mistral5Fp8KvCache? _fp8Cache;
    private readonly int _capacity;
    private int _position;
    private bool _disposed;

    /// <summary>Loads one indexed sparse-attention block and allocates bounded caches for one sequence.</summary>
    public Mistral5SparseMixer(IBackend backend, Mistral5Checkpoint checkpoint, int blockIndex, int capacity)
        : this(backend, checkpoint, GetTargetPrefix(checkpoint, blockIndex), checkpoint.Config, capacity, useBf16Cache: false)
    {
    }

    /// <summary>Loads indexed attention under an explicit layer namespace with independent K/V cache storage.</summary>
    internal Mistral5SparseMixer(IBackend backend, Mistral5Checkpoint checkpoint, string prefix, Mistral5Config config,
        int capacity, bool useBf16Cache)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("The Mistral 5 sparse reference currently requires a CPU backend.");
        _backend = backend;
        _config = config;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(capacity, _config.ContextLength);
        if (useBf16Cache && _config.KeyValueUsesFp8)
            throw new ArgumentException("Mistral 5 attention cannot use both BF16 and FP8 K/V storage.", nameof(useBf16Cache));
        if (_config.IndexUsesFp8 && _config.IndexHeadSize % 128 != 0)
            throw new InvalidDataException("Mistral 5 indexer FP8 requires one scale per 128 elements.");

        if (_config.KeyValueUsesFp8 && (_config.KvHeads != 1 || _config.AttentionHeadSize != Mistral5Fp8KvCache.HeadSize))
            throw new InvalidDataException("Mistral 5 FP8 cache requires a single 256-wide key/value head.");

        _capacity = capacity;
        int model = _config.HiddenSize, head = _config.AttentionHeadSize;
        int qColumns = checked(_config.AttentionHeads * head), kvColumns = checked(_config.KvHeads * head);
        int ih = _config.IndexHeads, id = _config.IndexHeadSize;
        string p = prefix + "attention.";
        try
        {
            _q = Own(Mistral5Projection.Load(checkpoint, p + "wq", qColumns, model));
            _k = Own(Mistral5Projection.Load(checkpoint, p + "wk", kvColumns, model));
            _v = Own(Mistral5Projection.Load(checkpoint, p + "wv", kvColumns, model));
            _out = Own(Mistral5Projection.Load(checkpoint, p + "wo", model, qColumns));
            _indexQ = Own(Mistral5Projection.Load(checkpoint, p + "indexer.wq_b", ih * id, model));
            _indexK = Own(Mistral5Projection.Load(checkpoint, p + "indexer.wk", id, model));
            _indexWeight = Own(Mistral5Projection.Load(checkpoint, p + "indexer.weights_proj", ih, model));
            _queryNorm = LoadNorm(checkpoint, p + "indexer.q_input_norm.weight", model);
            _queryBias = LoadNorm(checkpoint, p + "indexer.q_input_norm.bias", model);
            _keyNorm = LoadNorm(checkpoint, p + "indexer.k_norm.weight", id);
            _keyBias = LoadNorm(checkpoint, p + "indexer.k_norm.bias", id);
            if (_config.KeyValueUsesFp8)
            {
                _fp8Cache = Own(new Mistral5Fp8KvCache(capacity));
            }
            else
            {
                DType type = useBf16Cache ? DType.BF16 : DType.F32;
                _keyCache = Own(new Tensor(new TensorShape(capacity, kvColumns), type));
                _valueCache = Own(new Tensor(_keyCache.Shape, type));
                _ = _keyCache.AsRef();
                _ = _valueCache.AsRef();
            }
            _indexCache = Own(new Tensor(new TensorShape(capacity, id), DType.F32));
            _ = _indexCache.AsRef();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Starts a new sequence without touching unused cache rows.</summary>
    public void Reset() => Rewind(0);

    /// <summary>Discards an appended sparse tail by moving its visibility limit.</summary>
    internal void Rewind(int position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegative(position);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(position, _position);
        _position = position;
    }

    /// <summary>Projects normalized input [tokens, hidden], returns the attention update, and appends to the caches.</summary>
    public void Forward(Tensor output, Tensor input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (input.Shape.Rank != 2 || input.Shape[1] != _config.HiddenSize || output.Shape != input.Shape
            || input.DType != DType.F32 || output.DType != DType.F32 || input.Device != _backend.Device
            || output.Device != _backend.Device || input.Shape[0] < 1 || input.Shape[0] > _capacity - _position)
        {
            throw new ArgumentException("Mistral 5 sparse attention requires matching F32 [tokens, hidden] and available cache.");
        }
        int tokens = checked((int)input.Shape[0]), qHeads = _config.AttentionHeads, dim = _config.AttentionHeadSize;
        int indexHeads = _config.IndexHeads, indexDim = _config.IndexHeadSize;
        using Tensor q = new(new TensorShape(tokens, qHeads * dim), DType.F32);
        using Tensor scoresInput = new(input.Shape, DType.F32);
        using Tensor indexQ = new(new TensorShape(tokens, indexHeads * indexDim), DType.F32);
        using Tensor headWeights = new(new TensorShape(tokens, indexHeads), DType.F32);
        using Tensor result = new(q.Shape, DType.F32);
        using Tensor indexDest = _indexCache.SliceRows(_position, tokens);
        _q.Forward(_backend, q, input);
        AppendKeyValues(input, tokens, dim * _config.KvHeads);
        _backend.LayerNorm(scoresInput, input, _queryNorm, _queryBias, _config.IndexNormEpsilon);
        _indexQ.Forward(_backend, indexQ, scoresInput);
        _indexWeight.Forward(_backend, headWeights, input);
        _indexK.Forward(_backend, indexDest, input);
        _backend.LayerNorm(indexDest, indexDest, _keyNorm, _keyBias, _config.IndexNormEpsilon);
        if (_config.IndexUsesFp8)
        {
            RoundTripIndexer(indexQ.AsSpan<float>());
            RoundTripIndexer(indexDest.AsSpan<float>());
        }
        for (int t = 0; t < tokens; t++)
        {
            using Tensor query = q.SliceRows(t, 1);
            using Tensor queryHeads = indexQ.SliceRows(t, 1);
            using Tensor weights = headWeights.SliceRows(t, 1);
            using Tensor target = result.SliceRows(t, 1);
            AttendRow(target, query, queryHeads, weights, _position + t + 1);
        }
        _out.Forward(_backend, output, result);
        _position += tokens;
    }

    private static string GetTargetPrefix(Mistral5Checkpoint checkpoint, int blockIndex)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        Mistral5Config config = checkpoint.Config;
        ArgumentOutOfRangeException.ThrowIfNegative(blockIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockIndex, config.Blocks.Count);
        Mistral5Block block = config.Blocks[blockIndex];
        if (!block.HasIndexer || block.UsesDeltaProduct)
            throw new ArgumentException("The selected block does not have a sparse attention indexer.", nameof(blockIndex));
        return string.Create(CultureInfo.InvariantCulture, $"layers.{block.MixerSlot}.");
    }

    private void AttendRow(Tensor output, Tensor query, Tensor indexedQuery, Tensor headWeights, int keyCount)
    {
        int kvHeads = _config.KvHeads, dim = _config.AttentionHeadSize, top = Math.Min(_config.IndexTopK, keyCount);
        using Tensor keys = new(new TensorShape(top, kvHeads * dim), DType.F32);
        using Tensor values = new(keys.Shape, DType.F32);
        if (top == keyCount)
        {
            GatherKeyValues(keys, values, indices: null, keyCount);
        }
        else
        {
            int ih = _config.IndexHeads, id = _config.IndexHeadSize;
            using Tensor q = indexedQuery.Reshape(new TensorShape(1, ih, id));
            using Tensor scores = new(new TensorShape(1, keyCount), DType.F32);
            using Tensor limits = new(new TensorShape(1), DType.I32);
            limits.AsSpan<int>()[0] = keyCount;
            using Tensor indices = new(new TensorShape(1, top), DType.I32);
            LatentSource index = new(LatentEncoding.F32, _indexCache, null, keyCount, id);
            _backend.IndexerScores(scores, q, index, headWeights, limits, null, 1f / MathF.Sqrt(ih * id));
            _backend.SparseTopK(indices, scores, limits, top, 0);
            GatherKeyValues(keys, values, indices, keyCount);
        }

        int heads = _config.AttentionHeads;
        _backend.Attention(new AttentionCall
        {
            Output = AttentionOperand.TokenMajor(output, heads, dim),
            Query = AttentionOperand.TokenMajor(query, heads, dim),
            Key = AttentionOperand.TokenMajor(keys, kvHeads, dim),
            Value = AttentionOperand.TokenMajor(values, kvHeads, dim),
            Scale = 1f / MathF.Sqrt(dim),
        });
    }

    private void AppendKeyValues(Tensor input, int tokens, int columns)
    {
        TensorShape shape = new(tokens, columns);
        bool direct = _keyCache?.DType == DType.F32;
        using Tensor keys = direct ? _keyCache!.SliceRows(_position, tokens) : new(shape, DType.F32);
        using Tensor values = direct ? _valueCache!.SliceRows(_position, tokens) : new(shape, DType.F32);
        _k.Forward(_backend, keys, input);
        _v.Forward(_backend, values, input);
        if (_fp8Cache is not null)
            _fp8Cache.Append(_position, keys, values);
        else if (!direct)
        {
            using Tensor keyRows = _keyCache!.SliceRows(_position, tokens);
            using Tensor valueRows = _valueCache!.SliceRows(_position, tokens);
            StoreBf16Rows(keyRows, keys);
            StoreBf16Rows(valueRows, values);
        }
    }

    private void GatherKeyValues(Tensor keys, Tensor values, Tensor? indices, int keyCount)
    {
        if (_fp8Cache is not null)
        {
            _fp8Cache.Gather(keys, values, indices is null ? [] : indices.AsReadOnlySpan<int>());
        }
        else if (indices is not null)
        {
            _backend.GatherRows(keys, _keyCache!, indices);
            _backend.GatherRows(values, _valueCache!, indices);
        }
        else
        {
            using Tensor keyPrefix = _keyCache!.SliceRows(0, keyCount);
            using Tensor valuePrefix = _valueCache!.SliceRows(0, keyCount);
            CopyCacheRows(keys, keyPrefix);
            CopyCacheRows(values, valuePrefix);
        }
    }

    private static void StoreBf16Rows(Tensor destination, Tensor source)
    {
        ReadOnlySpan<float> input = source.AsReadOnlySpan<float>();
        Span<ushort> output = destination.AsSpan<ushort>();
        for (int i = 0; i < input.Length; i++)
            output[i] = BFloat16Bits.FromFloat(input[i]);
    }

    private void CopyCacheRows(Tensor destination, Tensor source)
    {
        if (source.DType == DType.F32)
        {
            _backend.CopyTo(destination, source);
            return;
        }
        ReadOnlySpan<ushort> input = source.AsReadOnlySpan<ushort>();
        Span<float> output = destination.AsSpan<float>();
        for (int i = 0; i < input.Length; i++)
            output[i] = BFloat16Bits.ToFloat(input[i]);
    }

    private static void RoundTripIndexer(Span<float> values)
    {
        Span<byte> codes = stackalloc byte[128];
        for (int start = 0; start < values.Length; start += 128)
        {
            Span<float> group = values.Slice(start, 128);
            float scale = LatentCodec.QuantizeFp8Group(group, codes, 1e-10f, out _);
            for (int i = 0; i < group.Length; i++)
                group[i] = LatentCodec.DecodeE4M3(codes[i]) * scale;
        }
    }

    private Tensor LoadNorm(Mistral5Checkpoint checkpoint, string key, int size)
    {
        using Tensor value = checkpoint.GetTensor(key);
        if (value.Shape != new TensorShape(size) || (value.DType != DType.BF16 && value.DType != DType.F32))
            throw new InvalidDataException($"Invalid Mistral 5 layer norm parameter '{key}'.");
        return Own(value.CastTo(DType.F32));
    }

    private T Own<T>(T value) where T : IDisposable
    {
        _owned.Add(value);
        return value;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IDisposable value in _owned)
            value.Dispose();
    }
}
