namespace HartsyInference.LLM.Sampling;

/// <summary>The span of the generated-token history the penalty steps look at: the most recent <c>lastN</c> tokens, or all of them when
/// <c>lastN</c> is negative.</summary>
internal static class PenaltyWindow
{
    /// <summary>The first history index inside the window.</summary>
    public static int Start(int historyCount, int lastN) => lastN < 0 ? 0 : Math.Max(0, historyCount - lastN);
}
