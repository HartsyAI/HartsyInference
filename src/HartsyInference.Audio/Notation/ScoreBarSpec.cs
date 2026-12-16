namespace HartsyInference.Audio.Notation;

/// <summary>One bar to write: its meter and key, and the section label that starts at or carries through it.</summary>
/// <param name="Section">A label that starts here; null keeps the label of the bar before.</param>
public readonly record struct ScoreBarSpec(int Numerator, int Denominator, string Key, string? Section = null);
