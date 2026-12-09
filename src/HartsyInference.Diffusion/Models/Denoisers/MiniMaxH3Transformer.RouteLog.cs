using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

// Route visibility: the chunk decision and the attention row a forward will plan, logged once per route and generation.
public sealed unsafe partial class MiniMaxH3Transformer
{
    /// <summary>The routes already logged in this generation. A generation runs many forwards (steps, and the unconditional pass at its
    /// own length), so the first forward of each distinct route logs and the rest are silent; <see cref="ResetRouteLog"/> starts a new
    /// generation. The backend is keyed by its identity hash, so a disposed backend is not kept alive.</summary>
    private readonly HashSet<(int Backend, string Shard, int Seq, int ChunkRows, bool Sparse, bool Biased)> _loggedRoutes = [];

    /// <summary>Starts a generation: the next forward of every route logs again. Pipelines call it before their denoise loop.</summary>
    internal void ResetRouteLog()
    {
        lock (_loggedRoutes)
        {
            _loggedRoutes.Clear();
        }
    }

    /// <summary>Logs the chunk decision and the attention row this forward's attention plans, the first time each route is seen in a
    /// generation. Planning launches nothing and reads no operand data, so this changes no result; a planning failure is logged, never thrown.</summary>
    internal void LogRoute(IBackend backend, int seq, int chunkRows, long freeBytes, bool sparse, Tensor? bias, string shard = "")
    {
        lock (_loggedRoutes)
        {
            // A backstop for a caller that never resets: the set stays small.
            if (_loggedRoutes.Count >= 64) _loggedRoutes.Clear();
            if (!_loggedRoutes.Add((RuntimeHelpers.GetHashCode(backend), shard, seq, chunkRows, sparse, bias is not null))) return;
        }
        bool chunked = seq > chunkRows;
        string chunk = !chunked ? "attention/MLP dense (unchunked)"
            : sparse ? $"MLP chunked at {chunkRows} rows; attention via the sparse session"
            : $"attention/MLP chunked at {chunkRows} rows";
        string row;
        if (sparse)
        {
            row = "video sparse attention session";
        }
        else
        {
            row = chunked
                ? PlannedRow(backend, chunkRows, seq, null, layerNumerics: false)
                    + (seq % chunkRows is int tail and > 0
                        ? $", tail chunk of {tail} rows: {PlannedRow(backend, tail, seq, null, layerNumerics: false)}" : "")
                : PlannedRow(backend, seq, seq, bias, layerNumerics: true);
        }
        string prefix = shard.Length > 0 ? $"[MiniMaxH3] {shard}: " : "[MiniMaxH3] ";
        Logs.Info($"{prefix}seq={seq} {chunk} (freeBytes={freeBytes}); attention row {row}.");
    }

    /// <summary>The row the backend plans for one head-major F32 attention call of <paramref name="queryRows"/> queries over
    /// <paramref name="keyRows"/> keys: the layer's numerics on the dense route, the legacy SDPA entry's on the chunked one, as each issues it.</summary>
    private string PlannedRow(IBackend backend, int queryRows, int keyRows, Tensor? bias, bool layerNumerics)
    {
        int heads = _config.NumAttentionHeads, hd = _config.AttentionHeadDim;
        // Shape descriptors, not tensors of the forward: the borrowing constructor with no address owns no storage, allocates
        // nothing and is never materialized (planning reads shapes only), so the route log cannot fail, shift or absorb an
        // allocation of the forward it describes. Nothing to dispose.
        Tensor q = Descriptor(heads, queryRows, hd), k = Descriptor(heads, keyRows, hd), v = Descriptor(heads, keyRows, hd);
        Tensor output = Descriptor(heads, queryRows, hd);
        AttentionCall call = AttentionCall.FromScaledDotProductAttention(output, q, k, v, bias, 1f / MathF.Sqrt(hd), allowF16: false);
        if (layerNumerics)
        {
            call = call with { Numerics = _attention.Config.Numerics };
        }
        try
        {
            return backend.PlanAttention(in call).RowId;
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            // Only the planner's own refusal or validation is caught; nothing above it allocates.
            return $"planning failed ({error.GetType().Name}: {error.Message})";
        }
    }

    private static Tensor Descriptor(int heads, int rows, int headDim) =>
        new((void*)null, new TensorShape(1, heads, rows, headDim), DType.F32);
}
