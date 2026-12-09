using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

// Route visibility: the chunk decision and the attention row a forward will plan, logged once per route.
public sealed unsafe partial class MiniMaxH3Transformer
{
    /// <summary>The routes already logged. A generation runs many forwards (steps, and the unconditional pass at its own length), so the
    /// first forward of each distinct route logs and the rest are silent. A later generation on the same route does not log again.</summary>
    private readonly HashSet<(IBackend Backend, string Shard, int Seq, int ChunkRows, bool Sparse, bool Biased)> _loggedRoutes = [];

    /// <summary>Logs the chunk decision and the attention row this forward's attention plans, the first time each route is seen.
    /// Planning launches nothing and reads no operand data, so this changes no result; a planning failure is logged, never thrown.</summary>
    private void LogRoute(IBackend backend, int seq, int chunkRows, long freeBytes, bool sparse, Tensor? bias, string shard = "")
    {
        lock (_loggedRoutes)
        {
            if (_loggedRoutes.Count >= 64) _loggedRoutes.Clear();
            if (!_loggedRoutes.Add((backend, shard, seq, chunkRows, sparse, bias is not null))) return;
        }
        bool chunked = !sparse && seq > chunkRows;
        string chunk = seq > chunkRows ? $"chunked at {chunkRows} rows" : "dense (unchunked)";
        string row;
        if (sparse)
        {
            row = "video sparse attention session";
        }
        else
        {
            try
            {
                row = chunked
                    ? PlannedRow(backend, Math.Min(chunkRows, seq), seq, null, layerNumerics: false)
                        + (seq % chunkRows is int tail and > 0
                            ? $", tail chunk of {tail} rows: {PlannedRow(backend, tail, seq, null, layerNumerics: false)}" : "")
                    : PlannedRow(backend, seq, seq, bias, layerNumerics: true);
            }
            catch (Exception error)
            {
                row = $"planning failed ({error.GetType().Name}: {error.Message})";
            }
        }
        string prefix = shard.Length > 0 ? $"[MiniMaxH3] {shard}: " : "[MiniMaxH3] ";
        Logs.Info($"{prefix}seq={seq} attention/MLP {chunk} (freeBytes={freeBytes}); attention row {row}.");
    }

    /// <summary>The row the backend plans for one head-major F32 attention call of <paramref name="queryRows"/> queries over
    /// <paramref name="keyRows"/> keys: the layer's numerics on the dense route, the legacy SDPA entry's on the chunked one, as each issues it.</summary>
    private string PlannedRow(IBackend backend, int queryRows, int keyRows, Tensor? bias, bool layerNumerics)
    {
        int heads = _config.NumAttentionHeads, hd = _config.AttentionHeadDim;
        // Shape only: planning never touches the storage, which a new tensor allocates on first touch.
        using Tensor q = new(new TensorShape(1, heads, queryRows, hd), DType.F32);
        using Tensor k = new(new TensorShape(1, heads, keyRows, hd), DType.F32);
        using Tensor v = new(new TensorShape(1, heads, keyRows, hd), DType.F32);
        using Tensor output = new(new TensorShape(1, heads, queryRows, hd), DType.F32);
        AttentionCall call = AttentionCall.FromScaledDotProductAttention(output, q, k, v, bias, 1f / MathF.Sqrt(hd), allowF16: false);
        if (layerNumerics)
        {
            call = call with { Numerics = _attention.Config.Numerics };
        }
        return backend.PlanAttention(in call).RowId;
    }
}
