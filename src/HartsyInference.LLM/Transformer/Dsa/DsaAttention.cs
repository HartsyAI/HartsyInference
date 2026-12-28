using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer.Sparse;

namespace HartsyInference.LLM.Transformer.Dsa;

/// <summary>Host reference for one DSA attention layer (vLLM-ERNIE <c>Ernie5_5DSAAttention</c>, <c>compress_ratio</c> -2): low-rank
/// queries and a shared key/value latent (MLA), RoPE on the trailing query/key slice, a per-head sink, a sparse key set of an indexer
/// top-k plus a sliding window, an optional head mix, an optional sigmoid output gate, and the output projection.</summary>
/// <remarks>
/// <para>The attention runs in the absorbed MQA form the reference's sparse kernel uses: each head's no-position query is multiplied
/// into the latent space by its <c>kv_b_proj</c> key rows, every head attends the same <c>[latent | rotated key]</c> rows, the value is
/// the latent prefix of each row, and each head's latent output is expanded by its value rows. Every dot product equals the
/// expanded form's, so the scale stays <c>QkHeadDim^-0.5</c>. The per-query attention goes through <see cref="IBackend.Attention"/>
/// over the gathered rows of that query's sparse set.</para>
/// <para>Latent rows are cached in F32. The reference may store them in an FP8 MLA cache, depending on the serving configuration.</para>
/// </remarks>
public sealed class DsaAttention : IDisposable
{
    private readonly IBackend _backend;
    private readonly DsaAttentionSettings _s;
    private readonly DsaAttentionWeights _w;
    private readonly IRopeRowSource? _rope;
    private readonly IDsaKeySelector _selector;
    private Tensor? _keyAbsorb;
    private Tensor? _valueExpand;

    /// <param name="backend">Runs every projection, norm, rotation and the attention itself.</param>
    /// <param name="settings">Shape of this layer.</param>
    /// <param name="weights">This layer's weights; <c>KvB</c> is folded into absorption matrices here and not read afterwards.</param>
    /// <param name="rope">Rotary rows for the main query/key slice, <c>QkRopeDim / 2</c> wide, covering every position that will be seen.</param>
    /// <param name="indexerRope">Rotary rows for the indexer slice, <c>Indexer.RopeDim / 2</c> wide; ERNIE 5.5 uses the same plain table.</param>
    public DsaAttention(IBackend backend, DsaAttentionSettings settings, DsaAttentionWeights weights, IRopeRowSource rope, IRopeRowSource indexerRope)
        : this(backend, settings, weights, rope, TokenTopKSelector(backend, settings, weights, indexerRope))
    {
    }

    /// <param name="backend">Runs every projection, norm, rotation and the attention itself.</param>
    /// <param name="settings">Shape of this layer; its <c>Indexer</c> is unused here.</param>
    /// <param name="weights">This layer's weights; its <c>Indexer</c> is unused here.</param>
    /// <param name="rope">Rotary rows for the main query/key slice, <c>QkRopeDim / 2</c> wide, covering every position that will be seen; null when <c>QkRopeDim</c> is 0 (NoPE).</param>
    /// <param name="selector">Picks the rows each query attends; owned and disposed with the layer.</param>
    public DsaAttention(IBackend backend, DsaAttentionSettings settings, DsaAttentionWeights weights, IRopeRowSource? rope, IDsaKeySelector selector)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(selector);
        settings.Validate();
        if (settings.QkRopeDim > 0)
        {
            ArgumentNullException.ThrowIfNull(rope);
            if (rope.HalfDim * 2 != settings.QkRopeDim) throw new ArgumentException("The rope table width must equal QkRopeDim.", nameof(rope));
        }
        else if (rope is not null)
        {
            throw new ArgumentException("A NoPE layer (QkRopeDim 0) takes no rope table.", nameof(rope));
        }
        int h = settings.Heads, qkv = settings.QkNopeDim + settings.VDim;
        DsaIndexer.RequireShape(weights.QA, settings.QLoraRank, settings.Dim, "q_a_proj");
        DsaIndexer.RequireShape(weights.KvA, settings.LatentDim, settings.Dim, "kv_a_proj_with_mqa");
        DsaIndexer.RequireShape(weights.QB, h * settings.QkHeadDim, settings.QLoraRank, "q_b_proj");
        if (weights.ValueExpansion is { } expansion)
        {
            if (weights.KvB.DType != DType.F32 || weights.KvB.Shape != new TensorShape(h, settings.QkNopeDim, settings.KvLoraRank)
                || expansion.DType != DType.F32 || expansion.Shape != new TensorShape(h, settings.KvLoraRank, settings.VDim))
                throw new ArgumentException("Expected per-head F32 key absorption and value expansion matrices.", nameof(weights));
        }
        else
        {
            DsaIndexer.RequireShape(weights.KvB, h * qkv, settings.KvLoraRank, "kv_b_proj");
        }
        DsaIndexer.RequireShape(weights.WoB, settings.Dim, h * settings.VDim, "wo_b");
        if (weights.OGate is { } gate)
            DsaIndexer.RequireShape(gate, settings.HeadWiseGate ? h : h * settings.VDim,
                settings.GateFromHidden ? settings.Dim : settings.QLoraRank, "o_gate");
        if (weights.QANorm.ElementCount != settings.QLoraRank || weights.KvANorm.ElementCount != settings.KvLoraRank)
            throw new ArgumentException("The latent norms must match QLoraRank and KvLoraRank.", nameof(weights));
        if (weights.Sink is { } sink && (sink.DType != DType.F32 || sink.ElementCount != h))
            throw new ArgumentException("The sink must be F32 with one logit per head.", nameof(weights));
        if (weights.HeadMix is { } mix && (mix.DType != DType.F32 || mix.Shape.Rank != 2 || mix.Shape[0] != h || mix.Shape[1] != h))
            throw new ArgumentException("The head mix must be F32 [Heads, Heads].", nameof(weights));
        _backend = backend;
        _s = settings;
        _w = weights;
        _rope = rope;
        _selector = selector;
        (_keyAbsorb, _valueExpand) = weights.ValueExpansion is { } values
            ? (weights.KvB.Reshape(weights.KvB.Shape), values.Reshape(values.Shape))
            : FoldKvB(weights.KvB, settings);
    }

    private static DsaIndexerSelector TokenTopKSelector(IBackend backend, DsaAttentionSettings settings, DsaAttentionWeights weights, IRopeRowSource indexerRope)
    {
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(indexerRope);
        DsaIndexerSettings indexer = settings.Indexer ?? throw new ArgumentException("A token top-k layer needs settings.Indexer.", nameof(settings));
        DsaIndexerWeights indexerWeights = weights.Indexer ?? throw new ArgumentException("A token top-k layer needs weights.Indexer.", nameof(weights));
        return new DsaIndexerSelector(backend, new DsaIndexer(backend, indexer, indexerWeights, indexerRope, settings.Dim, settings.QLoraRank), settings.Window);
    }

    /// <summary>The shape this layer was built with, used to size its per-sequence state.</summary>
    public DsaAttentionSettings Settings => _s;

    /// <summary>Runs the layer over <paramref name="tokens"/> rows at positions <c>startPos ..</c> and writes <c>[tokens, Dim]</c> to
    /// <paramref name="y"/>. Any chunk length works; a call at position 0 starts a new sequence, any other must continue the state.</summary>
    /// <remarks>The indexer scores each chunk as one F32 <c>[tokens, startPos + tokens]</c> buffer (<see cref="DsaIndexer.Select"/>), so a
    /// long prompt should be prefilled in bounded chunks.</remarks>
    /// <param name="x">Normalized hidden states, <c>[tokens, Dim]</c>.</param>
    public void Forward(ReadOnlySpan<float> x, int tokens, int startPos, DsaAttentionState state, Span<float> y) =>
        ForwardSelected(x, tokens, startPos, state, y);

    /// <summary>Returns the rows selected for this chunk so other layers can reuse them. With a prefix, the selection addresses the
    /// first visit's cache and the current visit contributes its causal window to the same softmax.</summary>
    internal DsaKeySelection ForwardSelected(ReadOnlySpan<float> x, int tokens, int startPos, DsaAttentionState state, Span<float> y,
        DsaKeySelection? reuse = null, DsaAttentionState? prefix = null, int window = 0)
    {
        ArgumentNullException.ThrowIfNull(state);
        DsaAttentionSettings s = _s;
        if (tokens < 1) throw new ArgumentOutOfRangeException(nameof(tokens));
        if (x.Length != (long)tokens * s.Dim || y.Length != x.Length) throw new ArgumentException("x and y must each hold tokens x Dim values.");
        if (startPos != 0 && startPos != state.Length) throw new InvalidOperationException($"The state holds {state.Length} positions; this call starts at {startPos}.");
        if (startPos + tokens > state.Capacity) throw new InvalidOperationException("The DSA cache is full; allocate state for a longer sequence.");
        if (_rope is not null && startPos + tokens > _rope.Length) throw new ArgumentOutOfRangeException(nameof(startPos), "The rope table does not reach this position.");
        Tensor keyAbsorb = _keyAbsorb ?? throw new ObjectDisposedException(nameof(DsaAttention));
        Tensor valueExpand = _valueExpand!;
        if (prefix is not null && (reuse is null || ReferenceEquals(state, prefix) || window < 1 || prefix.Length != startPos + tokens
            || prefix.Latent.Shape[1] != s.LatentDim))
            throw new ArgumentException("Two-bank DSA needs the first visit's selection, a separate aligned cache and a positive window.");
        if (prefix is null && window != 0)
            throw new ArgumentException("A second window requires a prefix cache.", nameof(window));
        if (reuse is not null) ValidateSelection(reuse, tokens, startPos);
        if (startPos == 0) state.Reset();
        int h = s.Heads, kvr = s.KvLoraRank, rd = s.QkRopeDim, latent = s.LatentDim, endPos = startPos + tokens;
        int[] positions = HostOps.Range(startPos, tokens);

        // A prefill row also feeds the cached latent and the sparse key selection. Keep its input
        // precision independent of whether the same row arrives alone during decode.
        float[] qLatent = HostOps.Project(_backend, x, tokens, s.Dim, _w.QA, s.QLoraRank, preserveF32Input: true);
        HostOps.RmsNorm(_backend, qLatent, s.QLoraRank, _w.QANorm, s.NormEps);
        float[] q = HostOps.Project(_backend, qLatent, tokens, s.QLoraRank, _w.QB, h * s.QkHeadDim, preserveF32Input: true);
        if (_rope is not null) PartialRotary.Rotate(_backend, _rope, rd, q, [1, tokens, h, s.QkHeadDim], positions, inverse: false, s.RopePairing);

        // the latent row is [RMS-normed latent | rotated shared key], cached at its position
        float[] kv = HostOps.Project(_backend, x, tokens, s.Dim, _w.KvA, latent, preserveF32Input: true);
        float[] kvLatent = new float[tokens * kvr], keyPe = new float[tokens * rd];
        for (int t = 0; t < tokens; t++)
        {
            kv.AsSpan(t * latent, kvr).CopyTo(kvLatent.AsSpan(t * kvr, kvr));
            kv.AsSpan(t * latent + kvr, rd).CopyTo(keyPe.AsSpan(t * rd, rd));
        }
        HostOps.RmsNorm(_backend, kvLatent, kvr, _w.KvANorm, s.NormEps);
        if (_rope is not null) PartialRotary.Rotate(_backend, _rope, rd, keyPe, [1, tokens, rd], positions, inverse: false, s.RopePairing);
        Span<float> cache = state.Latent.AsSpan<float>();
        for (int t = 0; t < tokens; t++)
        {
            kvLatent.AsSpan(t * kvr, kvr).CopyTo(cache.Slice((startPos + t) * latent, kvr));
            keyPe.AsSpan(t * rd, rd).CopyTo(cache.Slice((startPos + t) * latent + kvr, rd));
        }

        if (reuse is null) _selector.Append(x, tokens, startPos, state.IndexKeys);
        state.Length = endPos;
        DsaKeySelection selection = reuse ?? _selector.Select(x, qLatent, positions, endPos, state.IndexKeys);

        float[] query = AbsorbQueries(q, tokens, keyAbsorb);
        float[] latentOut = Attend(query, tokens, selection, state, prefix, window);
        float[] o = ExpandValues(latentOut, tokens, valueExpand);

        if (_w.OGate is { } gateWeight)
        {
            // ERNIE gates from the query latent; Kimi's g_proj gates from the hidden state (GateFromHidden).
            float[] gateIn = s.GateFromHidden ? x.ToArray() : qLatent;
            int gateCols = s.GateFromHidden ? s.Dim : s.QLoraRank;
            float[] logits = HostOps.Project(_backend, gateIn, tokens, gateCols, gateWeight,
                s.HeadWiseGate ? h : h * s.VDim, preserveF32Input: true);
            if (s.HeadWiseGate) AttentionOutputGate.ApplyPerHead(o, logits, s.VDim);
            else AttentionOutputGate.ApplySigmoid(o, logits);
        }
        HostOps.Project(_backend, o, tokens, h * s.VDim, _w.WoB, s.Dim, preserveF32Input: true).CopyTo(y);
        return selection;
    }

    private static void ValidateSelection(DsaKeySelection selection, int tokens, int startPos)
    {
        if (selection.Width < 1 || selection.Counts.Length != tokens || selection.Rows.Length != (long)tokens * selection.Width)
            throw new ArgumentException("The selection must contain one row per query.", nameof(selection));
        for (int t = 0; t < tokens; t++)
        {
            int count = selection.Counts[t];
            if (count < 1 || count > selection.Width || selection.Rows.AsSpan(t * selection.Width, count).ContainsAnyExceptInRange(0, startPos + t))
                throw new ArgumentException("The selection must contain only causal cache slots.", nameof(selection));
        }
    }

    // [tokens, heads, QkHeadDim] queries to [tokens, heads, LatentDim]: the no-position part times each head's key rows, then the rotated part.
    private float[] AbsorbQueries(float[] q, int tokens, Tensor keyAbsorb)
    {
        int h = _s.Heads, nope = _s.QkNopeDim, rd = _s.QkRopeDim, qk = _s.QkHeadDim, kvr = _s.KvLoraRank, latent = _s.LatentDim;
        using Tensor nopeT = new(new TensorShape(h, tokens, nope), DType.F32);
        Span<float> nopeHm = nopeT.AsSpan<float>();
        for (int t = 0; t < tokens; t++)
            for (int head = 0; head < h; head++)
                q.AsSpan((t * h + head) * qk, nope).CopyTo(nopeHm.Slice((head * tokens + t) * nope, nope));
        using Tensor absorbed = new(new TensorShape(h, tokens, kvr), DType.F32);
        _backend.BatchedMatMul(absorbed, nopeT, keyAbsorb);
        ReadOnlySpan<float> a = absorbed.AsReadOnlySpan<float>();
        float[] query = new float[tokens * h * latent];
        for (int t = 0; t < tokens; t++)
            for (int head = 0; head < h; head++)
            {
                int dst = (t * h + head) * latent;
                a.Slice((head * tokens + t) * kvr, kvr).CopyTo(query.AsSpan(dst, kvr));
                q.AsSpan((t * h + head) * qk + nope, rd).CopyTo(query.AsSpan(dst + kvr, rd));
            }
        return query;
    }

    // Each query attends the rows its selection names; K is the whole latent row, V its latent prefix (MQA, one KV head).
    private float[] Attend(float[] query, int tokens, DsaKeySelection selection, DsaAttentionState state,
        DsaAttentionState? prefix, int window)
    {
        int h = _s.Heads, kvr = _s.KvLoraRank, latent = _s.LatentDim;
        float[] latentOut = new float[tokens * h * kvr];
        for (int t = 0; t < tokens; t++)
        {
            int end = state.Length - tokens + t + 1;
            int local = Math.Min(window, end);
            int selected = selection.Counts[t];
            int count = selected + local;
            using Tensor keys = new(new TensorShape(count, latent), DType.F32);
            ReadOnlySpan<int> rows = selection.Rows.AsSpan(t * selection.Width, selected);
            if (prefix is null)
                _backend.GatherRows(keys, state.Latent, rows);
            else
            {
                // The same position can appear in both banks with different values. Keep both in one attention call.
                using Tensor sparse = new(new TensorShape(selected, latent), DType.F32);
                _backend.GatherRows(sparse, prefix.Latent, rows);
                using Tensor recent = state.Latent.SliceRows(end - local, local);
                _backend.Concat(keys, [sparse, recent], 0);
            }
            using Tensor qT = HostMath.Tensor(query.AsSpan(t * h * latent, h * latent), 1, h * latent);
            using Tensor oT = new(new TensorShape(1, h * kvr), DType.F32);
            AttentionCall call = new()
            {
                Query = AttentionOperand.TokenMajor(qT, h, latent),
                Key = AttentionOperand.Packed(keys, count, latent, 0, 1, latent),
                Value = AttentionOperand.Packed(keys, count, latent, 0, 1, kvr),
                Output = AttentionOperand.TokenMajor(oT, h, kvr),
                Scale = _s.Scale,
                Logits = new AttentionLogitTerms(0f, _w.Sink, null),
            };
            _backend.Attention(in call);
            oT.AsReadOnlySpan<float>().CopyTo(latentOut.AsSpan(t * h * kvr, h * kvr));
        }
        return latentOut;
    }

    // [tokens, heads, KvLoraRank] latent outputs to [tokens, heads * VDim] values, through the optional head mix.
    private float[] ExpandValues(float[] latentOut, int tokens, Tensor valueExpand)
    {
        int h = _s.Heads, kvr = _s.KvLoraRank, vd = _s.VDim;
        using Tensor latentHm = new(new TensorShape(h, tokens, kvr), DType.F32);
        Span<float> l = latentHm.AsSpan<float>();
        for (int t = 0; t < tokens; t++)
            for (int head = 0; head < h; head++)
                latentOut.AsSpan((t * h + head) * kvr, kvr).CopyTo(l.Slice((head * tokens + t) * kvr, kvr));
        using Tensor values = new(new TensorShape(h, tokens, vd), DType.F32);
        _backend.BatchedMatMul(values, latentHm, valueExpand);
        Tensor result = values;
        using Tensor? mixed = _w.HeadMix is null ? null : new Tensor(new TensorShape(h, tokens * vd), DType.F32);
        if (_w.HeadMix is { } mix)
        {
            using Tensor flat = values.Reshape(new TensorShape(h, tokens * vd));
            HeadMix.Apply(_backend, mix, flat, mixed!);
            result = mixed!;
        }
        ReadOnlySpan<float> r = result.AsReadOnlySpan<float>();
        float[] o = new float[tokens * h * vd];
        for (int head = 0; head < h; head++)
            for (int t = 0; t < tokens; t++)
                r.Slice((head * tokens + t) * vd, vd).CopyTo(o.AsSpan((t * h + head) * vd, vd));
        return o;
    }

    // Splits kv_b_proj into per-head key-absorption [heads, nope, kvr] and value-expansion [heads, kvr, vd] matrices, once at load.
    private static (Tensor KeyAbsorb, Tensor ValueExpand) FoldKvB(Tensor kvB, DsaAttentionSettings s)
    {
        // TODO(kimi): kv_b_proj is kept as a second F32 copy here, for the absorb and expand matrices, beside the loader's own copy. Finish it by
        // folding in the checkpoint dtype or dropping the source copy once both matrices are built.
        int h = s.Heads, nope = s.QkNopeDim, vd = s.VDim, kvr = s.KvLoraRank, per = nope + vd;
        Tensor f32 = ProjectionOps.EnsureF32(kvB);
        Tensor? keyAbsorb = null, valueExpand = null;
        try
        {
            ReadOnlySpan<float> w = f32.AsReadOnlySpan<float>();
            keyAbsorb = new Tensor(new TensorShape(h, nope, kvr), DType.F32);
            valueExpand = new Tensor(new TensorShape(h, kvr, vd), DType.F32);
            Span<float> k = keyAbsorb.AsSpan<float>(), v = valueExpand.AsSpan<float>();
            for (int head = 0; head < h; head++)
            {
                w.Slice(head * per * kvr, nope * kvr).CopyTo(k.Slice(head * nope * kvr, nope * kvr));
                for (int j = 0; j < vd; j++)
                {
                    ReadOnlySpan<float> src = w.Slice((head * per + nope + j) * kvr, kvr);
                    for (int c = 0; c < kvr; c++) v[(head * kvr + c) * vd + j] = src[c];
                }
            }
            return (keyAbsorb, valueExpand);
        }
        catch
        {
            valueExpand?.Dispose();
            keyAbsorb?.Dispose();
            throw;
        }
        finally
        {
            if (!ReferenceEquals(f32, kvB)) f32.Dispose();
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Interlocked.Exchange(ref _keyAbsorb, null)?.Dispose();
        Interlocked.Exchange(ref _valueExpand, null)?.Dispose();
        _selector.Dispose();
    }
}
