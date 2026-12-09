using HartsyInference.Core.Backends.Experts;

namespace HartsyInference.Core.Moe.Residency;

/// <summary>Least-recently-used eviction: the victim is the candidate routed longest ago, an expert never routed before any routed one.
/// Ranked by its last access, which changes only when it is routed, so a cache finds the victim from the front of its rank index.</summary>
public sealed class LruResidencyPolicy : IRankedResidencyPolicy
{
    private readonly Dictionary<ExpertKey, ulong> _lastAccess = [];
    private ulong _clock;

    /// <inheritdoc/>
    public string Name => "Lru";

    /// <inheritdoc/>
    public double RankSlack => 0.0;

    /// <inheritdoc/>
    public double ZeroScoreRank => -1.0;

    /// <inheritdoc/>
    public ExpertKey? Incumbent => null;

    /// <inheritdoc/>
    public void NoteAccess(ExpertKey key) => _lastAccess[key] = ++_clock;

    /// <inheritdoc/>
    public void NoteInsert(ExpertKey key)
    {
    }

    /// <inheritdoc/>
    public void NoteEvict(ExpertKey key)
    {
    }

    /// <inheritdoc/>
    public double RankOf(ExpertKey key) => _lastAccess.TryGetValue(key, out ulong last) ? last : double.NegativeInfinity;

    /// <inheritdoc/>
    public double ScoreOf(ExpertKey key) => _lastAccess.TryGetValue(key, out ulong last) ? last : 0.0;

    /// <inheritdoc/>
    public ExpertKey ChooseVictim(ReadOnlySpan<ExpertKey> candidates)
    {
        if (candidates.IsEmpty) throw new ArgumentException("No candidates.", nameof(candidates));
        ExpertKey victim = candidates[0];
        double oldest = ScoreOf(victim);
        for (int i = 1; i < candidates.Length; i++)
        {
            double score = ScoreOf(candidates[i]);
            if (score < oldest)
            {
                victim = candidates[i];
                oldest = score;
            }
        }
        return victim;
    }

    /// <inheritdoc/>
    public void Reset()
    {
        _lastAccess.Clear();
        _clock = 0;
    }
}
