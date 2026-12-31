using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

// Attention: the AttentionCall contract and its planner, the legacy SDPA and Flash entries, video sparse attention,
// neighborhood and deformable attention, KV append, and the single-latent sparse-attention, indexer and
// hyper-connection primitives. Backends without a kernel refuse attention; host execution is an explicit caller choice.
public partial interface IBackend
{
    /// <summary>Notes the headroom a streaming scope's planner leaves free (<c>HeadroomBytes</c>, model- and token-derived, not free memory) while the
    /// scope is open. Under <c>numerics.tileFromDevice</c> the attention gate budget is half of it. 0 clears the note (scope disposed). The default ignores it.</summary>
    void NoteAttentionHeadroom(long bytes) { }

    /// <summary>Tries causal F32 grouped attention with learned distance bias, a per-query sink and sigmoid output gates.</summary>
    /// <remarks>Query, output and gate are [rows, heads * 128], sinks [rows, heads], clipped relative queries
    /// [rows, heads * 16], distance bias [extent, 16]. The last rows of [positions, 2 * kvHeads * 128] contain the
    /// current keys followed by values in each row. Window zero means full history. False leaves output untouched.</remarks>
    bool TryRelativeAttentionPrefill(Tensor output, Tensor query, Tensor kv, Tensor relative, Tensor bias,
        Tensor sinks, Tensor gate, int window) => false;

    /// <summary>Runs one attention call (docs/ATTENTION_CONTRACT.md). A backend with kernel rows overrides this with its
    /// planner; the default validates then refuses the call. Call <see cref="AttentionHostReference.Run"/> explicitly for host execution.</summary>
    void Attention(in AttentionCall call)
    {
        AttentionCallValidation.Validate(in call);
        throw new AttentionUnsupportedException(
            $"{GetType().Name} declares no attention rows. Call AttentionHostReference.Run explicitly for host execution.");
    }

    /// <summary>The kernel <see cref="Attention"/> would run for <paramref name="call"/> and why; launches nothing. Planning
    /// validates the call, so a malformed one throws here as it would in <see cref="Attention"/>.</summary>
    AttentionPlan PlanAttention(in AttentionCall call)
    {
        AttentionCallValidation.Validate(in call);
        return new(null, null, "no attention rows; call AttentionHostReference.Run explicitly for host execution", null);
    }

    /// <summary>Says that a call shaped like <paramref name="call"/> will run soon, so the backend may prepare what the kernel it would
    /// plan needs (on CUDA, the cuDNN execution plan of that shape, built on a worker thread). Launches nothing, reads no operand data and
    /// changes no result: the call later runs as it would have. The operands only give the shape and views. The default does nothing.</summary>
    void PrepareAttention(in AttentionCall call) { }

    /// <summary>Whether <see cref="DecodeTreeMerge"/> runs on this backend. False by default: a caller then merges some other
    /// way, and a call made anyway is refused.</summary>
    bool HasDecodeMerge => false;

    /// <summary>The speculative-decode merge (<see cref="DecodeMergeReference"/>): folds a verify step's own rows into an
    /// attention result computed over the committed prefix alone, joining the two softmaxes through the prefix LSE.</summary>
    /// <param name="merged">Output, F32 <c>[B, S, H × D]</c>; may be <paramref name="prefixOutput"/> itself.</param>
    /// <param name="prefixOutput">The step's rows attended over the committed prefix only, F32 <c>[B, S, H × D]</c>.</param>
    /// <param name="prefixLse">The natural-log LSE of those rows, F32 <c>[B, H, S]</c>, as a decode with
    /// <see cref="AttentionCall.Lse"/> writes it; negative infinity for a row whose prefix was empty.</param>
    /// <param name="query">The step's queries, F32 <c>[B, H, S, D]</c>.</param>
    /// <param name="key">The step's own keys, F32 <c>[B, Hkv, S, D]</c>.</param>
    /// <param name="value">The step's own values, F32 <c>[B, Hkv, S, D]</c>.</param>
    /// <param name="mask">One entry per row: bit <c>t</c> set means the row attends step row <c>t</c>
    /// (<see cref="DecodeMergeReference.CausalStepMask"/> for a causal step).</param>
    /// <param name="scale">The score multiplier; null is <c>D^-1/2</c>.</param>
    /// <exception cref="NotSupportedException">The backend has no merge; see <see cref="HasDecodeMerge"/>.</exception>
    void DecodeTreeMerge(Tensor merged, Tensor prefixOutput, Tensor prefixLse, Tensor query, Tensor key, Tensor value, ReadOnlySpan<int> mask,
        float? scale = null) => throw NotSupportedPrimitive(nameof(DecodeTreeMerge));

    /// <summary>Whether <see cref="SolAttention"/> runs on this backend. False by default, and a call made anyway is refused.</summary>
    bool HasSolAttention => false;

    /// <summary>General Sol-Attn (<see cref="SolAttentionReference"/>): tokens in blocks of 64, each query block reading some
    /// key blocks token by token and the rest, when the tail is on, as one pooled entry each.</summary>
    /// <param name="output">F32 <c>[B, T, H, D]</c>; must not be an input.</param>
    /// <param name="query">F32 <c>[B, T, H, D]</c>.</param>
    /// <param name="key">F32 <c>[B, T, H, D]</c>.</param>
    /// <param name="value">F32 <c>[B, T, H, D]</c>.</param>
    /// <param name="options">Routing, sinks, tail, bias and block lengths. A backend may refuse an option it has no kernel for.</param>
    /// <param name="routed">When not empty, receives which key blocks each query block read exactly, as
    /// <c>[B, H, queryBlock, keyBlock]</c>.</param>
    /// <exception cref="NotSupportedException">The backend has no Sol-Attn, or none for an option the call uses.</exception>
    void SolAttention(Tensor output, Tensor query, Tensor key, Tensor value, SolAttentionOptions options, Span<bool> routed = default) =>
        throw NotSupportedPrimitive(nameof(SolAttention));

    /// <summary>Whether <see cref="BlockSparseAttention"/> runs on this backend. False by default, and a call made anyway is
    /// refused.</summary>
    bool HasBlockSparseAttention => false;

    /// <summary>Block-sparse attention over a 3D token grid (<see cref="BlockSparseAttentionReference"/>): each query block scores
    /// every key block by the dot product of the two blocks' mean rows, keeps the highest, and its tokens attend exactly those
    /// blocks' keys. Operands and output are in <c>(T, H, W)</c> raster order.</summary>
    /// <param name="output">F32 or BF16 <c>[B, H, Sq, D]</c>; must not be an input.</param>
    /// <param name="query">F32 or BF16 <c>[B, H, Sq, D]</c>, already normed and rotated.</param>
    /// <param name="key">The query's dtype, <c>[B, H, Sk, D]</c>.</param>
    /// <param name="value">The query's dtype, <c>[B, H, Sk, D]</c>.</param>
    /// <param name="options">The grids, blocks, sparsity and score multiplier. A backend may refuse a head dim or a block count it
    /// has no kernel for.</param>
    /// <param name="selected">When not null, receives each query block's key blocks, ascending, as I32
    /// <c>[B, H, QueryBlocks, SelectedBlocks]</c>.</param>
    /// <exception cref="NotSupportedException">The backend has no block-sparse attention; see
    /// <see cref="HasBlockSparseAttention"/>.</exception>
    void BlockSparseAttention(Tensor output, Tensor query, Tensor key, Tensor value, BlockSparseAttentionOptions options,
        Tensor? selected = null) => throw NotSupportedPrimitive(nameof(BlockSparseAttention));

    /// <summary>Whether the backend has any kernel that reads paged keys and values. False by default, and a caller then
    /// builds no paged call at all.</summary>
    bool HasPagedAttention => false;

    /// <summary>Whether <see cref="Attention"/> would run <paramref name="call"/>, whose keys and values are paged
    /// (<see cref="AttentionCall.KvPages"/>), on a kernel that follows the page table. False by default: the caller then
    /// gathers the rows into a contiguous buffer and issues an ordinary call. It allocates nothing, so it is asked per call.</summary>
    bool AdmitsPagedAttention(in AttentionCall call) => false;

    /// <summary>Whether the backend's token-major INT8 attention v2 row would take an unmasked, equal-head, aligned call of this
    /// shape now (CUDA's M.4); an attention layer keeps such a call token-major instead of permuting it for SageAttention.</summary>
    bool Int8AttentionV2TakesTokenMajor(int batch, int heads, int queryTokens, int keys, int headDim, DType dtype) => false;

    /// <summary>Attention where one latent row is both key and value: per token and head, softmax over the scaled
    /// dot products of the indexed rows plus the head's fp32 sink, then the weighted sum of those rows.
    /// See <see cref="SparseLatentAttentionReference.Apply"/> for the exact index and sink rules.</summary>
    /// <param name="output">F32 <c>[tokens,heads,dim]</c>.</param>
    /// <param name="query">F32 <c>[tokens,heads,dim]</c>.</param>
    /// <param name="window">Sliding-window ring with exactly <paramref name="windowSlots"/> rows.</param>
    /// <param name="main">Compressed cache addressed after the ring; may be empty.</param>
    /// <param name="indices">I32 <c>[tokens,k]</c>; -1 is skipped.</param>
    /// <param name="sink">F32 <c>[heads]</c>, joins the softmax denominator only.</param>
    void SparseLatentAttention(Tensor output, Tensor query, in LatentSource window, in LatentSource main,
        Tensor indices, int windowSlots, Tensor sink, float scale) =>
        throw NotSupportedPrimitive(nameof(SparseLatentAttention));

    /// <summary>Indexer scores <c>scale * sum_h relu(q[t,h] . key[n]) * headWeights[t,h]</c>, masked to -infinity at
    /// <c>n >= compressLens[t]</c> and where <paramref name="candidates"/> is zero.</summary>
    /// <param name="scores">F32 <c>[tokens,keys.Rows]</c>.</param>
    /// <param name="query">F32 <c>[tokens,heads,dim]</c>, already rotated and quantize-dequantized.</param>
    /// <param name="headWeights">F32 <c>[tokens,heads]</c>.</param>
    /// <param name="compressLens">I32 <c>[tokens]</c> visible key count per query.</param>
    /// <param name="candidates">Optional U8 <c>[tokens,keys.Rows]</c> allow-mask.</param>
    void IndexerScores(Tensor scores, Tensor query, in LatentSource keys, Tensor headWeights, Tensor compressLens,
        Tensor? candidates, float scale) =>
        throw NotSupportedPrimitive(nameof(IndexerScores));

    /// <summary>Splits mixes <c>[tokens,(2+hc)*hc]</c> into <c>pre[tokens,hc]</c>, <c>post[tokens,hc]</c> and a Sinkhorn-normalized
    /// <c>comb[tokens,hc,hc]</c>; see <see cref="HcReference.SplitSinkhorn"/>.</summary>
    /// <param name="scale">F32 <c>[3]</c> for pre, post and comb.</param>
    /// <param name="bias">F32 <c>[(2+hc)*hc]</c>.</param>
    /// <param name="eps">Epsilon added to the comb Sinkhorn normalizers.</param>
    /// <param name="preEps">Epsilon added to the sigmoid pre gates.</param>
    /// <param name="postMult">Multiplier on the sigmoid post gates (DeepSeek-V4.1 and ERNIE-5.5 both use 2).</param>
    void HcSplitSinkhorn(Tensor pre, Tensor post, Tensor comb, Tensor mixes, Tensor scale, Tensor bias, int hc,
        int iters, float eps, float preEps, float postMult) =>
        throw NotSupportedPrimitive(nameof(HcSplitSinkhorn));

    /// <summary>Collapses the streams of <c>x[tokens,hc,dim]</c> into <c>output[tokens,dim]</c> weighted by <c>pre[tokens,hc]</c>.</summary>
    void HcPreMix(Tensor output, Tensor x, Tensor pre) =>
        throw NotSupportedPrimitive(nameof(HcPreMix));

    /// <summary>Expands <c>x[tokens,dim]</c> to <c>output[tokens,hc,dim]</c> and mixes in <c>residual[tokens,hc,dim]</c>
    /// through <c>post[tokens,hc]</c> and <c>comb[tokens,hc,hc]</c>; <paramref name="output"/> must not alias the residual.</summary>
    void HcPostMix(Tensor output, Tensor x, Tensor residual, Tensor post, Tensor comb) =>
        throw NotSupportedPrimitive(nameof(HcPostMix));

    /// <summary>The read side of a gated residual over <c>x[rows, n, d]</c> (Qwen4's <c>GatedResidual</c>): the group RMSNorm times
    /// <paramref name="normScale"/> (<c>[n·d]</c>, Qwen4's folded <c>1 + w</c>) gives <c>xn</c>; <c>mixed[rows, d]</c> is the mean over groups of <c>sigmoid(up · silu(down · xn / n)) · xn</c>,
    /// and with <paramref name="injectWeight"/> <c>[n, n·d]</c>, <c>inject[rows, n] = 2 · sigmoid(injectWeight · xn / n)</c>. F32;
    /// <paramref name="down"/> is <c>[r, n·d]</c> and <paramref name="up"/> <c>[n·d, r]</c>. Reference: <see cref="HcGatedCompose.Read"/>.</summary>
    void HcGatedRead(Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down, Tensor up, Tensor? injectWeight, float eps)
        => HcGatedCompose.Read(this, mixed, inject, x, normScale, down, up, injectWeight, eps);

    /// <summary>Whether <see cref="HcGatedRead"/> also takes Q8_0 down, up and inject projections, as a GGUF stores them, with the result of
    /// the decoded F32 weights. A caller holding packed projections keeps F32 copies for a backend that does not.</summary>
    bool HcGatedReadsQ8_0 => false;

    /// <summary>The write side of the gated residual: <c>output[t, g, c] = residual[t, g, c] + inject[t, g] · sub[t, c]</c> over
    /// <c>residual[rows, n, d]</c>. F32; the output must not alias the residual.</summary>
    void HcGatedWrite(Tensor output, Tensor residual, Tensor sub, Tensor inject)
        => HcGatedCompose.Write(this, output, residual, sub, inject);

    /// <summary>Replaces F32 values with their quantize-dequantize round trip in <paramref name="encoding"/>,
    /// per group along the last dimension.</summary>
    void ActQuantDequantInPlace(Tensor x, LatentEncoding encoding) =>
        throw NotSupportedPrimitive(nameof(ActQuantDequantInPlace));

    /// <summary>Fills I32 <paramref name="indices"/> with the sliding-window ring slots per query, -1 for empty;
    /// see <see cref="WindowIndicesReference.Apply"/> for the shape and ordering.</summary>
    void BuildWindowIndices(Tensor indices, int windowSize, int seqLen, int startPos) =>
        throw NotSupportedPrimitive(nameof(BuildWindowIndices));

    /// <summary>3D neighborhood attention over <c>[batch, T, H, W, heads, headDim]</c>: each query attends the keys of its
    /// <paramref name="window"/>, which slides inward at the borders so every query sees the same number of keys, with
    /// <paramref name="scale"/> on the scores (1 when the caller folded it into q). The output is the q grid or its flat
    /// <c>[tokens, heads · headDim]</c> form and must not share storage with any input. F32. Contract:
    /// <see cref="Contracts.NeighborhoodAttentionContract"/>; reference: <see cref="NeighborhoodAttentionReference"/>.</summary>
    void NeighborhoodAttention(Tensor output, Tensor q, Tensor k, Tensor v, in NeighborhoodWindow window, float scale)
        => NeighborhoodAttentionReference.Apply(output, q, k, v, window, scale);

    /// <summary>Whether this backend can execute the versioned MiniMax-H3 video sparse-attention contract without
    /// falling back to dense attention. Planning must check this before model construction.</summary>
    bool SupportsVideoSparseAttention => false;

    /// <summary>Creates persistent generation-scoped VSA state. The default refuses so unsupported backends cannot
    /// silently reinterpret a sparse checkpoint as dense attention.</summary>
    IVideoSparseAttentionSession CreateVideoSparseAttentionSession(VideoSparseAttentionPlan plan)
        => throw new NotSupportedException($"{GetType().Name} does not support video sparse attention.");

    /// <summary>Scaled dot-product attention: output = softmax(Q @ K^T / sqrt(d)) @ V</summary>
    /// <param name="allowF16">When true, a backend MAY run the attention in F16 for speed (halves score-matrix
    /// traffic + F16 tensor cores). Callers pass true ONLY when pre-softmax scores are bounded — e.g. Q/K are
    /// RMS/L2-normalized (Wan) — since unbounded scores (some fp8 archs) overflow F16 and produce black output.</param>
    void ScaledDotProductAttention(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask, float scale, bool allowF16 = false);

    /// <summary>Whether <see cref="ScaledDotProductAttentionTokenMajor"/> is served; false means the caller must
    /// build head-major <c>[B,H,S,D]</c> tensors and use <see cref="ScaledDotProductAttention"/> instead.</summary>
    bool SupportsTokenMajorAttention => false;

    /// <summary>SDPA whose Q/K/V/output are TOKEN-MAJOR <c>[S, heads*headDim]</c> (or that one sequence as
    /// <c>[1, S, heads*headDim]</c> or <c>[1, S, heads, headDim]</c>) — the layout a Linear already emits and <c>to_out</c>
    /// already wants, so the caller pays no permute on either side. Semantics are otherwise identical to
    /// <see cref="ScaledDotProductAttention"/>.</summary>
    void ScaledDotProductAttentionTokenMajor(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask,
        int heads, int headDim, float scale, bool allowF16 = false)
        => throw new NotSupportedException($"{GetType().Name} does not serve token-major attention; check SupportsTokenMajorAttention first.");

    /// <summary>Whether the grouped-query overload of <see cref="ScaledDotProductAttentionTokenMajor(Tensor, Tensor, Tensor, Tensor, Tensor?, int, int, int, float, bool)"/>
    /// is served, reading K/V with fewer heads than Q without repeating them.</summary>
    bool SupportsTokenMajorGqaAttention => false;

    /// <summary>Token-major SDPA with <paramref name="kvHeads"/> K/V heads shared across <paramref name="heads"/> query
    /// heads: Q/output are <c>[S, heads*headDim]</c>, K/V are <c>[Skv, kvHeads*headDim]</c>, and query head h reads
    /// kv head <c>h / (heads/kvHeads)</c>.</summary>
    void ScaledDotProductAttentionTokenMajor(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask,
        int heads, int kvHeads, int headDim, float scale, bool allowF16 = false)
        => throw new NotSupportedException($"{GetType().Name} does not serve grouped-query token-major attention; check SupportsTokenMajorGqaAttention first.");

    /// <summary>True when the backend has the GPU-resident decode toolkit, so autoregressive decoders (e.g. Zonos) can run fully on-device.</summary>
    bool FlashDecodeSupported => false;

    /// <summary>Fused online-softmax attention that never materializes the score matrix; grouped-query aware (head h reads kv h/kvGroup).
    /// The default builds an <see cref="AttentionCall"/> and runs <see cref="Attention"/>, so a backend without an override
    /// serves this entry through its kernel rows or refuses it.</summary>
    /// <param name="causal">When true, query row r (absolute position qOffset+r) attends keys 0..qOffset+r; otherwise all Lk keys.</param>
    /// <param name="softcap">&gt; 0 soft-caps each logit via <c>softcap·tanh(score/softcap)</c> before softmax (Gemma-2); 0 disables it.</param>
    /// <param name="sink">Non-null <c>[Hq]</c> F32 tensor (GPT-OSS sinks): each head's sink logit joins the softmax denominator only.</param>
    /// <param name="slidingWindow">&gt; 0 restricts each query to the most recent N keys (Gemma-2/3, Cohere2, GPT-OSS); else full causal.</param>
    /// <param name="alibiSlopes">Non-null <c>[Hq]</c> F32 tensor: adds ALiBi penalty <c>slope_h·(k_pos−q_pos)</c> (MPT/BLOOM/Falcon/Jais).</param>
    unsafe void FlashAttention(Tensor output, Tensor query, Tensor key, Tensor value, int kvLen, int kvGroup, bool causal, int qOffset, float scale, float softcap = 0f, Tensor? sink = null, int slidingWindow = 0, Tensor? alibiSlopes = null)
    {
        AttentionCall.ValidateFlashGroup(query, key, kvGroup);
        Attention(AttentionCall.FromFlashAttention(output, query, key, value, kvLen, causal, qOffset, scale, softcap, sink, slidingWindow, alibiSlopes));
    }

    /// <summary>In-place KV-cache append: writes newKv <c>[1,H,tNew,D]</c> into the fixed buffer, avoiding the Concat-grown cache's O(n²).</summary>
    unsafe void KvCacheAppend(Tensor buffer, Tensor newKv, int offset)
    {
        if (buffer.DType != DType.F32 || newKv.DType != DType.F32)
            throw new NotSupportedException("KvCacheAppend default fallback only supports F32.");
        int h = (int)buffer.Shape[1];
        int maxSeq = (int)buffer.Shape[2];
        int d = (int)buffer.Shape[3];
        int tNew = (int)newKv.Shape[2];
        float* bp = (float*)buffer.DataPointer;
        float* np = (float*)newKv.DataPointer;
        for (int hi = 0; hi < h; hi++)
        {
            long srcBase = (long)hi * tNew * d;
            long dstBase = ((long)hi * maxSeq + offset) * d;
            Buffer.MemoryCopy(np + srcBase, bp + dstBase, (long)tNew * d * 4, (long)tNew * d * 4);
        }
    }

    /// <summary>Multi-scale deformable attention (Deformable DETR): softmaxes logits, samples value maps, accumulates weighted taps.</summary>
    /// <param name="refPoints"><c>[q·refQueryStride + l·refLevelStride + coord]</c> — GDINO uses per-level refs, RT-DETR shares one.</param>
    unsafe void DeformableAttention(Tensor output, Tensor value, Tensor sampOff, Tensor attnLogits,
        Tensor refPoints, ReadOnlySpan<int> spatialShapes, ReadOnlySpan<int> levelStart,
        int heads, int levels, int points, int coords, int refQueryStride, int refLevelStride)
    {
        if (output.DType != DType.F32 || value.DType != DType.F32 || sampOff.DType != DType.F32
            || attnLogits.DType != DType.F32 || refPoints.DType != DType.F32)
            throw new NotSupportedException("DeformableAttention default fallback only supports F32.");
        if (coords != 2 && coords != 4)
            throw new ArgumentException($"DeformableAttention coords must be 2 or 4, got {coords}.");

        int nq = (int)output.Shape[1];
        int d = (int)output.Shape[output.Shape.Rank - 1];
        int hd = d / heads;
        int lp = levels * points;

        float* offP = (float*)sampOff.DataPointer;
        float* atP = (float*)attnLogits.DataPointer;
        float* valP = (float*)value.DataPointer;
        float* refP = (float*)refPoints.DataPointer;
        float* outP = (float*)output.DataPointer;

        for (int q = 0; q < nq; q++)
        {
            long refBase = (long)q * refQueryStride;
            for (int h = 0; h < heads; h++)
            {
                long outOff = ((long)q * heads + h) * hd;
                for (int c = 0; c < hd; c++) outP[outOff + c] = 0f;

                // softmax denominator over lp for this (query, head)
                long aBase = ((long)q * heads + h) * lp;
                float amax = float.NegativeInfinity;
                for (int i = 0; i < lp; i++) { float v = atP[aBase + i]; if (v > amax) amax = v; }
                float asum = 0f;
                for (int i = 0; i < lp; i++) asum += MathF.Exp(atP[aBase + i] - amax);
                float invSum = 1f / asum;

                for (int l = 0; l < levels; l++)
                {
                    int hL = spatialShapes[l * 2 + 0], wL = spatialShapes[l * 2 + 1], start = levelStart[l];
                    long refOff = refBase + (long)l * refLevelStride;
                    float refX = refP[refOff + 0], refY = refP[refOff + 1];
                    float refW = coords == 4 ? refP[refOff + 2] : 0f;
                    float refH = coords == 4 ? refP[refOff + 3] : 0f;
                    for (int p = 0; p < points; p++)
                    {
                        long offIdx = ((((long)q * heads + h) * levels + l) * points + p) * 2;
                        float ox = offP[offIdx + 0], oy = offP[offIdx + 1];
                        float locX, locY;
                        if (coords == 2)
                        {
                            locX = refX + ox / wL;
                            locY = refY + oy / hL;
                        }
                        else
                        {
                            locX = refX + ox / points * refW * 0.5f;
                            locY = refY + oy / points * refH * 0.5f;
                        }
                        float weight = MathF.Exp(atP[aBase + l * points + p] - amax) * invSum;
                        float gx = 2f * locX - 1f, gy = 2f * locY - 1f;
                        float ix = ((gx + 1f) * wL - 1f) * 0.5f;
                        float iy = ((gy + 1f) * hL - 1f) * 0.5f;
                        int x0 = (int)MathF.Floor(ix), y0 = (int)MathF.Floor(iy);
                        int x1 = x0 + 1, y1 = y0 + 1;
                        float wx1 = ix - x0, wx0 = 1f - wx1, wy1 = iy - y0, wy0 = 1f - wy1;
                        bool x0ok = x0 >= 0 && x0 < wL, x1ok = x1 >= 0 && x1 < wL;
                        bool y0ok = y0 >= 0 && y0 < hL, y1ok = y1 >= 0 && y1 < hL;
                        long chanOff = (long)h * hd;
                        for (int c = 0; c < hd; c++)
                        {
                            float acc = 0f;
                            if (y0ok && x0ok) acc += wy0 * wx0 * valP[((long)start + (long)y0 * wL + x0) * d + chanOff + c];
                            if (y0ok && x1ok) acc += wy0 * wx1 * valP[((long)start + (long)y0 * wL + x1) * d + chanOff + c];
                            if (y1ok && x0ok) acc += wy1 * wx0 * valP[((long)start + (long)y1 * wL + x0) * d + chanOff + c];
                            if (y1ok && x1ok) acc += wy1 * wx1 * valP[((long)start + (long)y1 * wL + x1) * d + chanOff + c];
                            outP[outOff + c] += weight * acc;
                        }
                    }
                }
            }
        }
    }
}
