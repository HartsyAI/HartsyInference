using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes;

/// <summary>What one music family can generate, as opposed to what it recommends (<see cref="MusicDefaults"/>). A
/// recipe's defaults must satisfy these limits.</summary>
public sealed record MusicConstraints
{
    /// <summary>The longest clip the family's model can render in seconds; null when the family has no cap of its own.</summary>
    /// <remarks>A request asking for more is refused by name before any model loads.</remarks>
    public double? MaxDurationSeconds { get; init; }

    /// <summary>The input groups the family reads. Null means the recipe does not declare them, which skips the unused-input check.</summary>
    public MusicInputs? Inputs { get; init; }

    /// <summary>Inputs outside <see cref="Inputs"/> that are refused by name instead of reported, because the loader throws on them or a silent result would hide them.</summary>
    public MusicInputs Refused { get; init; }

    /// <summary>The stages a run of the family can save and resume at, in run order (YuE2: <c>semantic</c>, <c>acoustic</c>, <c>decode</c>); null for a family with none. A request that saves or resumes stages is refused by name without it.</summary>
    public IReadOnlyList<string>? Stages { get; init; }

    /// <summary>The names the family accepts as <see cref="MusicRequest.Decoder"/> besides <c>standard</c> and a local file; null for a family that takes no decoder choice, which refuses the field by name.</summary>
    public IReadOnlyList<string>? Decoders { get; init; }

    /// <summary>Inputs that set the clip's length themselves (a source clip the output follows), so <see cref="MusicRequest.Duration"/> is not checked while one of them is set.</summary>
    public MusicInputs LengthFromSource { get; init; }
}
