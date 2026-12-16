namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>Receives a named intermediate of <see cref="UniversalBrainEncoder.Encode"/> for the parity checks (<c>patches</c>, <c>cnn</c>, <c>space</c>, <c>time</c>,
/// <c>sequence</c>, <c>block0</c>); the values are valid only during the call. A delegate of its own because <c>Action</c> cannot carry a span on net8.</summary>
public delegate void UniversalBrainStageProbe(string stage, ReadOnlySpan<float> values);
