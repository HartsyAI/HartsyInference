namespace HartsyInference.Audio.Dsp.Alignment;

/// <summary>One run of identical non-blank labels in a frame-level CTC alignment, as frames <c>[Start, End)</c> with the mean of
/// their scores.</summary>
public readonly record struct CtcSpan(int Label, int Start, int End, float Score);
