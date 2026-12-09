using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

// Route visibility: the chunk decision of a forward and the attention rows its calls actually ran, logged once per route and
// generation.
public sealed unsafe partial class MiniMaxH3Transformer
{
    /// <summary>The chunk decision of one forward, held from <see cref="BeginRoute"/> to <see cref="EndRoute"/>.</summary>
    internal readonly record struct RouteDecision(IBackend Backend, string Shard, int Seq, int ChunkRows, long FreeBytes, bool Sparse,
        bool Biased);

    /// <summary>The routes already logged in this generation: the chunk decision plus the rows that ran. A generation runs many forwards
    /// (steps, and the unconditional pass at its own length), so the first forward of each distinct route logs, a forward whose rows
    /// differ logs again, and the rest are silent; <see cref="ResetRouteLog"/> starts a new generation. The backend is keyed by its
    /// identity hash, so a disposed backend is not kept alive.</summary>
    private readonly HashSet<(int Backend, string Shard, int Seq, int ChunkRows, bool Sparse, bool Biased,
        (string?, string?, string?, string?, bool) Rows)> _loggedRoutes = [];

    /// <summary>The last line <see cref="EndRoute"/> logged, for tests.</summary>
    internal string? LastRouteLine { get; private set; }

    /// <summary>The last line logged per shard label ("" for an unsharded forward), for tests.</summary>
    internal Dictionary<string, string> LastRouteLines { get; } = new(StringComparer.Ordinal);

    /// <summary>How many route lines <see cref="EndRoute"/> has logged, for tests.</summary>
    internal int RouteLinesLogged { get; private set; }

    /// <summary>Starts a generation: the next forward of every route logs again. Pipelines call it before their denoise loop.</summary>
    internal void ResetRouteLog()
    {
        lock (_loggedRoutes)
        {
            _loggedRoutes.Clear();
        }
    }

    /// <summary>Opens the forward's row tally (<see cref="AttentionRowTally"/>) and holds its chunk decision. Reads no VRAM, allocates
    /// no tensor and syncs nothing; the rows are those the backend reports once each call has run.</summary>
    internal RouteDecision BeginRoute(IBackend backend, int seq, int chunkRows, long freeBytes, bool sparse, Tensor? bias, string shard = "")
    {
        AttentionRowTally.Begin();
        return new RouteDecision(backend, shard, seq, chunkRows, freeBytes, sparse, bias is not null);
    }

    /// <summary>Closes the tally and logs the decision with the rows that ran, the first time this route and these rows are seen in a
    /// generation. Called after the block loop, so the rows are the forward's own, never a plan made before its activations existed.</summary>
    internal void EndRoute(in RouteDecision decision)
    {
        AttentionRowSnapshot rows = AttentionRowTally.End();
        lock (_loggedRoutes)
        {
            // A backstop for a caller that never resets: the set stays small.
            if (_loggedRoutes.Count >= 64) _loggedRoutes.Clear();
            if (!_loggedRoutes.Add((RuntimeHelpers.GetHashCode(decision.Backend), decision.Shard, decision.Seq, decision.ChunkRows,
                decision.Sparse, decision.Biased, rows.Rows)))
            {
                return;
            }
        }
        string chunk = decision.Seq <= decision.ChunkRows ? "attention/MLP dense (unchunked)"
            : decision.Sparse ? $"MLP chunked at {decision.ChunkRows} rows; attention via the sparse session"
            : $"attention/MLP chunked at {decision.ChunkRows} rows";
        string prefix = decision.Shard.Length > 0 ? $"[MiniMaxH3] {decision.Shard}: " : "[MiniMaxH3] ";
        string line = $"{prefix}seq={decision.Seq} {chunk} (freeBytes={decision.FreeBytes}); "
            + $"attention rows that ran: {rows.Describe()}.";
        LastRouteLine = line;
        lock (_loggedRoutes) LastRouteLines[decision.Shard] = line;
        RouteLinesLogged++;
        Logs.Info(line);
    }
}
