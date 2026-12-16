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
}
