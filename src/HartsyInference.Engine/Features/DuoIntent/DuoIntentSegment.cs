using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One forward of the stream.</summary>
/// <param name="Role">Upstream's role name: <c>system</c>, <c>user_prompt</c>, <c>no_barge_in_wait</c>, <c>assistant_ntp</c>,
/// <c>assistant_wait_fallback</c>.</param>
/// <param name="Ids">The forwarded ids.</param>
/// <param name="Start">The cache length before it.</param>
/// <param name="Stop">The cache length after it.</param>
/// <param name="Selected">Captured positions within the segment.</param>
/// <param name="Visuals">The chunk indices whose video filled its placeholder runs, or null.</param>
/// <param name="After">The model's mark after it.</param>
public sealed record DuoIntentSegment(string Role, int[] Ids, int Start, int Stop, int[] Selected, int[]? Visuals,
    Qwen3VlSessionMark After);
