using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>Each full-attention layer's indexer parameters as backend tensors, by layer.</summary>
    private readonly Dictionary<int, Qwen4SelectionWeights> _selection = [];

    /// <summary>1 once the slow masked fallback of <see cref="SelectedAttention"/> was logged; both pipeline stages may set it.</summary>
    private int _maskFallbackLogged;

    /// <summary>The reference attention route: a prefill of more than <see cref="DecodeAttentionRows"/> rows attends a compact copy of the cache
    /// with a host causal mask through the dense SDPA, and past the budget the sparse selection runs on the host (<see cref="Qwen4IndexerCache"/>,
    /// an additive mask over the whole cache) instead of on each layer's backend, its passes capped by the mask's size. The device route's
    /// attention is the decode-lengths kernel (F32 with <c>__expf</c> and split partials), which no precision knob reaches, so the exact mode
    /// (<c>numerics.sdpaNoTf32</c>, read when the model is built) takes this route for attention. That alone does not reproduce the old
    /// routes: the staged scan, the quantized expert kernels, the device n-gram rows, the many-row gated read and the grouped offload stay on
    /// unless their own knobs are off; the <c>old-routes</c> profile (<c>KnobProfiles.OldRoutes</c>) pins all of them. The reference of the
    /// parity tests; set it before a sequence's first call.</summary>
    internal bool HostSelection { get; set; } = EngineKnobs.SdpaNoTf32.Value;

    /// <summary>The indexer's <c>index_qk_proj</c> split into its query heads' and key head's rows, and its layernorm gains with
    /// <c>1 + w</c> folded, for every full-attention layer.</summary>
    private void BuildSelectionWeights()
    {
        int d = _cfg.HiddenSize, Hi = _cfg.IndexerHeads, Di = _cfg.IndexerHeadDim;
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (_cfg.IsLinear(i)) continue;
            string ip = Prefix + $"layers.{i}.self_attn.indexer.";
            float[] qk = _w[ip + "index_qk_proj.weight"];
            Tensor query = HostMath.Tensor(qk.AsSpan(0, Hi * Di * d), Hi * Di, d);
            Tensor key = HostMath.Tensor(qk.AsSpan(Hi * Di * d, Di * d), Di, d);
            Tensor qNorm = Folded(_w[ip + "q_layernorm.weight"], Di), kNorm = Folded(_w[ip + "k_layernorm.weight"], Di);
            _tensors[ip + "selection.query_proj"] = query;
            _tensors[ip + "selection.key_proj"] = key;
            _tensors[ip + "selection.q_norm"] = qNorm;
            _tensors[ip + "selection.k_norm"] = kNorm;
            _selection[i] = new Qwen4SelectionWeights(query, key, qNorm, kNorm);
        }
    }

    /// <summary>Attention past the selection budget on the layer's backend. The indexer's keys of the new rows join its device cache
    /// (<see cref="Qwen4AttentionCache.AppendIndexerKeys"/>); each new row's queries score every complete group (<see cref="IBackend.IndexerScores"/>),
    /// keep the best <c>budget / group</c> (<see cref="IBackend.SparseTopK"/>, ties to the lower group as the host's stable sort) and
    /// append their own incomplete group (<see cref="IBackend.MergeWindowTopK"/>). That list is the row's page table over the key and value
    /// cache, pages of one group: one attention call reads, per row, only the selected keys and the tail
    /// (<see cref="AttentionCall.FromPagedDecodeWithLengths"/>). <paramref name="qRot"/> is the rotated queries <c>[1, T, heads, head dim]</c>,
    /// <paramref name="cosT"/> and <paramref name="sinT"/> the step's rotary tables.</summary>
    private Tensor SelectedAttention(IBackend be, Qwen4AttentionCache cache, Tensor xT, Tensor qRot, Tensor gateRows, Tensor cosT, Tensor sinT,
        int P, int T, int layer, float scale, int[]? positions, string sa)
    {
        Qwen4SelectionWeights w = _selection[layer];
        int G = _cfg.IndexerCompressRatio, Hq = _cfg.NumHeads, hd = _cfg.HeadDim;
        int budgetGroups = _cfg.IndexerBudget / G, groups = (P + T) / G, kept = Math.Min(budgetGroups, groups);
        Tensor table;
        int[] lengths = new int[T];
        using (StageProfiler.Begin(be, StageName, "attn.select"))
        {
            cache.AppendIndexerKeys(be, xT, T, positions, w);
            int[] complete = new int[T];
            for (int t = 0; t < T; t++)
            {
                int seen = P + t + 1, c = seen / G;
                complete[t] = c;
                lengths[t] = Math.Min(c, kept) * G + seen - c * G;
            }
            if (kept == 0)
            {
                // No group is ever selected: each row reads its own incomplete group only.
                table = new Tensor(new TensorShape(T, 1), DType.I32);
                complete.CopyTo(table.AsSpan<int>());
            }
            else
            {
                table = SelectionTable(be, cache, w, xT, cosT, sinT, T, groups, kept, complete);
            }
        }
        using (table)
        {
            Tensor context = new(new TensorShape(T, Hq * hd), DType.F32);
            try
            {
                using Tensor q = qRot.IntoShape(new TensorShape(T, Hq, 1, hd));
                // Distinct pages: the top-k groups are distinct complete groups, and the row's own group is past every complete one.
                AttentionKvPages pages = new(table, G, (int)(cache.Keys.Shape[2] / G) - 1) { DistinctPages = true };
                AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(context, q, cache.Keys, cache.Values, pages, lengths, causal: true, scale);
                using StageProfiler.Scope sparse = StageProfiler.Begin(be, StageName, "attn.sparse");
                if (be.Device.IsCpu || be.PlanAttention(in call).Row is not null)
                {
                    be.Attention(in call);
                }
                else
                {
                    if (Interlocked.Exchange(ref _maskFallbackLogged, 1) == 0)
                    {
                        HartsyInference.Core.Logging.Logs.Warning($"[Qwen4] No attention row on {be.Device} reads the selection's page table (head dim {hd}, "
                            + $"pages of {G}); the selected attention runs as a dense call over a host mask of the whole cache, which is slow at long context.");
                    }
                    AttentionThroughMask(be, cache, q, table, lengths, context, P, T, scale);
                }
            }
            catch
            {
                context.Dispose();
                throw;
            }
            return GateAndProject(be, context, gateRows, T, Hq * hd, sa);
        }
    }

    /// <summary>Each of the <paramref name="T"/> new rows' page table: the best <paramref name="kept"/> complete groups by the indexer's score,
    /// in ascending order, then the row's own incomplete group (<c>[T, kept + 1]</c>, -1 where a row has fewer complete groups).</summary>
    private Tensor SelectionTable(IBackend be, Qwen4AttentionCache cache, Qwen4SelectionWeights w, Tensor xT, Tensor cosT, Tensor sinT, int T,
        int groups, int kept, int[] complete)
    {
        int Hi = _cfg.IndexerHeads, Di = _cfg.IndexerHeadDim;
        using Tensor queries = Project(be, xT, T, Hi * Di, w.QueryProjection);
        using Tensor queryRows = queries.IntoShape(new TensorShape(T * Hi, Di));
        using Tensor normed = new(new TensorShape(T * Hi, Di), DType.F32);
        be.RmsNorm(normed, queryRows, w.QueryNorm, _cfg.RmsNormEps);
        using Tensor rotated = normed.IntoShape(new TensorShape(1, T, Hi, Di));
        be.Rotary(RotaryCall.TokenMajor(rotated, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, _cfg.RotaryDim));
        using Tensor limits = new(new TensorShape(T), DType.I32);
        complete.CopyTo(limits.AsSpan<int>());
        using Tensor ones = new(new TensorShape(T, Hi), DType.F32);
        be.Fill(ones, 1f);
        using Tensor scores = new(new TensorShape(T, groups), DType.F32);
        using (StageProfiler.Begin(be, StageName, "attn.select.scores"))
        using (Tensor q3 = rotated.IntoShape(new TensorShape(T, Hi, Di)))
        {
            be.IndexerScores(scores, q3, new LatentSource(LatentEncoding.F32, cache.PooledKeys, null, groups, Di), ones, limits, null,
                1f / MathF.Sqrt(Di));
        }
        using Tensor topk = new(new TensorShape(T, kept), DType.I32);
        using (StageProfiler.Begin(be, StageName, "attn.select.topk"))
            be.SparseTopK(topk, scores, limits, kept, 0);
        Tensor table = new(new TensorShape(T, kept + 1), DType.I32);
        be.MergeWindowTopK(table, topk, limits, 1);
        return table;
    }

    /// <summary>The selected attention for a backend with no kernel that reads the page table (a head dim no decode kernel is built for):
    /// the table is read back and turned into an additive mask over the whole cache, which the dense attention takes. The same keys are
    /// attended; only test checkpoints take this.</summary>
    private void AttentionThroughMask(IBackend be, Qwen4AttentionCache cache, Tensor q, Tensor table, int[] lengths, Tensor context, int P, int T,
        float scale)
    {
        int G = _cfg.IndexerCompressRatio, Hq = _cfg.NumHeads, hd = _cfg.HeadDim, total = P + T, line = (int)(table.ElementCount / T);
        ReadOnlySpan<int> pages = table.AsReadOnlySpan<int>();
        float[] bias = new float[(long)T * total];
        Array.Fill(bias, float.NegativeInfinity);
        for (int t = 0; t < T; t++)
            for (int r = 0; r < lengths[t]; r++) bias[(long)t * total + pages[t * line + r / G] * G + r % G] = 0f;
        using Tensor qT = new(new TensorShape(1, Hq, T, hd), DType.F32);
        be.Permute0213(qT, q, T, Hq, hd);
        (Tensor kHead, Tensor vHead) = cache.Compact(be, total);
        using (kHead)
        using (vHead)
        using (Tensor maskT = HostMath.Tensor(bias, 1, 1, T, total))
        using (Tensor ctxHead = new(new TensorShape(1, Hq, T, hd), DType.F32))
        {
            be.ScaledDotProductAttention(ctxHead, qT, kHead, vHead, maskT, scale);
            be.Permute0213(context, ctxHead, Hq, T, hd);
        }
    }

    /// <summary><see cref="Project(IBackend, Tensor, int, int, string)"/> with the weight tensor itself.</summary>
    private static Tensor Project(IBackend be, Tensor x, int rows, int outDim, Tensor weight)
    {
        Tensor y = new(new TensorShape(rows, outDim), DType.F32);
        be.Linear(y, x, weight, null);
        return y;
    }
}
