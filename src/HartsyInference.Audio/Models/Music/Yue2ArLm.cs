using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Audio.Models.Music;

/// <summary>YuE2's autoregressive stack: the Qwen3-geometry LM that plans an ABC score and then emits semantic codec
/// tokens. It is a plain causal decoder with an output head — the interesting part is what happens to its KV cache
/// afterwards, which <see cref="Yue2AcousticTransformer"/> consumes as an attention prefix.</summary>
public sealed class Yue2ArLm : IDisposable
{
    private readonly GenericTransformer _transformer;
    private readonly Yue2Config _config;
    private Tensor? _semanticHead;
    private Tensor? _lastScratch;
    private Tensor? _semanticLogits;
    private int _disposed;

    public Yue2ArLm(Yue2Config config)
    {
        ArgumentNullException.ThrowIfNull(config);
        _config = config;
        _transformer = new GenericTransformer(BuildConfig(config.Ar, Yue2Protocol.VocabSize));
    }

    /// <summary>Layers in the stack; the acoustic transformer must match it one for one.</summary>
    public int NumLayers => _config.Ar.NumHiddenLayers;

    public int KvHeads => _config.Ar.NumKeyValueHeads;

    public int HeadDim => _config.Ar.HeadDim;

    /// <summary>Builds the shared decoder settings both YuE2 stacks run under. Split-half (NeoX) RoPE and per-head
    /// q/k RMSNorm are Qwen3 conventions the checkpoint follows; the embeddings are untied (the checkpoint ships a
    /// separate <c>lm_head</c>).</summary>
    internal static TransformerConfig BuildConfig(Models.LanguageModels.Qwen3.Qwen3Config body, int vocabSize) => new()
    {
        HiddenSize = body.HiddenSize,
        NumLayers = body.NumHiddenLayers,
        NumHeads = body.NumAttentionHeads,
        NumKvHeads = body.NumKeyValueHeads,
        HeadDim = body.HeadDim,
        IntermediateSize = body.IntermediateSize,
        VocabSize = vocabSize,
        MaxPositionEmbeddings = body.MaxPositionEmbeddings,
        RopeTheta = body.RopeTheta,
        RmsNormEps = body.RmsNormEps,
        AttentionBias = false,
        QkNorm = true,
        TieWordEmbeddings = false,
        Rope = RopeStyle.SplitHalf,
    };

    /// <summary>Loads the converted <c>text_encoders.</c> stack.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ThrowIfDisposed();
        _transformer.LoadWeights(weights, "model", "lm_head.weight");

        // The semantic pass can only ever draw from one contiguous 32,769-id run, so it gets its own head: an owned
        // BF16 row-slice (134 MB) that the per-token GEMM reads instead of the full 756 MB one.
        (int start, int count) = Yue2Protocol.Window(Yue2Phase.Semantic);
        if (weights.TryGetValue("lm_head.weight", out Tensor? head) && head.Shape.Rank == 2 && head.Shape[0] >= start + count)
            _semanticHead = SliceHeadWindow(head, start, count);
    }

    /// <summary>An owned copy of <paramref name="numRows"/> rows of a row-major 2-D weight, keeping its dtype — or, for
    /// a packed head, that row window decoded to plain floats.</summary>
    /// <remarks>The window is decoded rather than kept packed because its 32,769 rows are not a multiple of 4, which
    /// the cuBLASLt int8 path requires: a packed slice would fall back to dequantizing the whole window on the host
    /// once per token. Decoding it once here costs the same 134 MB the BF16 build already spends.</remarks>
    internal static unsafe Tensor SliceHeadWindow(Tensor src, int startRow, int numRows)
    {
        long cols = src.ElementCount / src.Shape[0];
        if (src.DType == DType.I8 && src.QuantInfo is { RowScale: not null } info)
        {
            QuantWeightInfo window = info.SliceRows(startRow, numRows, "lm_head.weight");
            using Tensor packed = src.SliceRows(startRow, numRows);
            return Int8ConvRotCodec.DequantToBf16(packed, window.RowScale!, window.ConvRotGroupSize);
        }
        if (src.DType.IsQuantized)
        {
            using Tensor packed = src.SliceRows(startRow, numRows);
            return GgufDequantizer.Dequantize(packed, DType.F16);
        }
        long rowBytes = src.DType.ComputeByteCount(cols);
        Tensor dst = new(new TensorShape(numRows, cols), src.DType);
        Buffer.MemoryCopy((byte*)src.DataPointer + startRow * rowBytes, (void*)dst.DataPointer,
            numRows * rowBytes, numRows * rowBytes);
        return dst;
    }

    /// <summary>A decode cache sized for <paramref name="maxSeqLen"/> tokens. One per CFG branch: the two branches
    /// have different prefixes and therefore different lengths, so they cannot share.</summary>
    public IKvCache CreateCache(int maxSeqLen)
        => KvCaches.ForDecode(NumLayers, KvHeads, HeadDim, maxSeqLen);

    /// <summary>Runs <paramref name="tokenIds"/> through the stack and writes the final position's logits over the
    /// full vocabulary into <paramref name="logits"/>. <paramref name="posStart"/> is the cache length before this
    /// call. The overload with a cancel token checks it between layers: pass it for a prefill, leave it off a one-token step.</summary>
    /// <remarks>The caller supplies the buffer because a song is up to 9,000 decode steps and the vocabulary is
    /// 184,704 wide — returning a fresh array per token would churn gigabytes through the GC.</remarks>
    public void Forward(IBackend backend, ReadOnlySpan<int> tokenIds, int posStart, IKvCache cache, Span<float> logits,
        Yue2Phase phase)
        => Forward(backend, tokenIds, posStart, cache, logits, phase, CancellationToken.None);

    /// <inheritdoc cref="Forward(IBackend, ReadOnlySpan{int}, int, IKvCache, Span{float}, Yue2Phase)"/>
    /// <param name="cancel">Checked between layers.</param>
    public void Forward(IBackend backend, ReadOnlySpan<int> tokenIds, int posStart, IKvCache cache, Span<float> logits,
        Yue2Phase phase, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(cache);
        ThrowIfDisposed();
        if (tokenIds.IsEmpty) throw new ArgumentException("YuE2 needs at least one token to run.", nameof(tokenIds));
        int width = Yue2Protocol.Window(phase).Count;
        if (logits.Length < width)
            throw new ArgumentException($"The logit buffer must hold {width} entries for the {phase} phase.", nameof(logits));

        using Tensor hidden = _transformer.Forward(backend, tokenIds, posStart, cache, cancel);

        // Project only the last position: a whole-prefill projection against a 184,704-wide head would cost more
        // than the prefill it followed.
        _lastScratch ??= new Tensor(new TensorShape(1, 1, _config.Ar.HiddenSize), DType.F32);
        backend.GatherRows(_lastScratch, hidden, [tokenIds.Length - 1]);
        Project(backend, _lastScratch, logits, phase);
    }

    /// <summary>Projects one post-final-norm hidden onto the phase's head window.</summary>
    private void Project(IBackend backend, Tensor last, Span<float> logits, Yue2Phase phase)
    {
        (int _, int count) = Yue2Protocol.Window(phase);
        if (phase == Yue2Phase.Semantic && _semanticHead is not null)
        {
            _semanticLogits ??= new Tensor(new TensorShape(1, 1, count), DType.F32);
            backend.Linear(_semanticLogits, last, _semanticHead, null);
            _semanticLogits.AsReadOnlySpan<float>()[..count].CopyTo(logits);
            return;
        }
        using Tensor projected = _transformer.ProjectLogits(backend, last, 1);
        Yue2HeadWindow.Copy(projected.AsReadOnlySpan<float>(), phase, logits);
    }

    /// <summary>A logit buffer sized for <paramref name="phase"/>'s head window, for <see cref="Forward"/> and
    /// <see cref="DecodeStep"/> to write into.</summary>
    public static float[] AllocateLogits(Yue2Phase phase) => new float[Yue2Protocol.Window(phase).Count];

    /// <summary>The per-layer post-RoPE K/V the acoustic transformer attends over. Returned as cache-owned views:
    /// the caller must consume them before the cache is reset or disposed.</summary>
    /// <remarks>Each tensor is the cache's <b>whole capacity</b> buffer, <c>[1, kv_heads, capacity, head_dim]</c>,
    /// not a view trimmed to the populated length — so a consumer must slice to <see cref="IKvCache.CurrentLength"/>
    /// and stride by the capacity, never by the token count.</remarks>
    public (Tensor Key, Tensor Value)[] ExportPrefix(IKvCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ThrowIfDisposed();
        (Tensor, Tensor)[] prefix = new (Tensor, Tensor)[NumLayers];
        for (int i = 0; i < NumLayers; i++) prefix[i] = (cache.KeyPrefix(i), cache.ValuePrefix(i));
        return prefix;
    }

    /// <summary>Every weight the stack runs on: the transformer's and the owned semantic head slice.</summary>
    /// <param name="includeFullHead">False leaves out the full 184,704-row head when the semantic slice is there to replace it, which is every pass except planning the score:
    /// the slice answers the semantic phase on its own.</param>
    /// <param name="includeRedundantSplits">False leaves out the separate q, k, v and gate, up tensors the transformer keeps beside its fused copies, which the forward never
    /// reads: a device upload of the canonical set holds each weight once.</param>
    public IEnumerable<Tensor> EnumerateWeights(bool includeFullHead = true, bool includeRedundantSplits = true)
    {
        // The head to leave out is the one the transformer holds and lists, not the checkpoint's tensor, so a head it converts on load is still the one skipped.
        Tensor? fullHead = !includeFullHead && _semanticHead is not null ? _transformer.OutputHead : null;
        foreach (Tensor weight in _transformer.EnumerateWeights(includeRedundantSplits))
        {
            if (fullHead is null || !ReferenceEquals(weight, fullHead)) yield return weight;
        }
        if (_semanticHead is not null) yield return _semanticHead;
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed != 0, this);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _semanticHead?.Dispose();
        _lastScratch?.Dispose();
        _semanticLogits?.Dispose();
        _transformer.Dispose();
    }
}
