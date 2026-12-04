namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>One unit the forced aligner timed (a word, or one CJK character), upstream's <c>ForcedAlignItem</c>.</summary>
/// <param name="Text">The unit as the aligner saw it: letters, numbers and apostrophes only.</param>
/// <param name="StartSeconds">Start, in seconds, rounded to the millisecond.</param>
/// <param name="EndSeconds">End, in seconds, rounded to the millisecond.</param>
public readonly record struct Qwen3AsrWord(string Text, double StartSeconds, double EndSeconds);
