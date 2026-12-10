namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One token of the user's transcript on the cropped clip's clock, in milliseconds.</summary>
/// <param name="TokenId">The Intent tokenizer's id.</param>
/// <param name="StartMs">Start of the aligned words it overlaps.</param>
/// <param name="EndMs">End, at least one past the start.</param>
/// <param name="CommitMs">When the token counts as heard: <c>max(start, end - 1)</c>.</param>
public readonly record struct DuoUserToken(int TokenId, double StartMs, double EndMs, double CommitMs);
