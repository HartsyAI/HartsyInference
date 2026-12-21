using HartsyInference.Audio.Notation;

namespace HartsyInference.API.Endpoints;

/// <summary>Answer of <c>/v1/native/music/score/transform</c>.</summary>
public sealed class NativeScoreTransformResponse
{
    /// <summary>The changed score.</summary>
    public required string Text { get; init; }

    /// <summary>What <c>instrumental</c> changed; null for <c>stripChords</c>.</summary>
    public InstrumentalSummary? Instrumental { get; init; }
}

/// <summary>What converting a score to its instrumental form changed.</summary>
public sealed record InstrumentalSummary(int VocalNotes, int InsNotes, int UnalteredInsNotes, int OutputInsNotes, bool ChordsKept,
    IReadOnlyList<ChangedInsNote> Changed, double DurationSeconds);
