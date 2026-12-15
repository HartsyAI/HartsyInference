using HartsyInference.Core.Exceptions;

namespace HartsyInference.LLM.Generation;

/// <summary>How many tokens a reply may take: a request's <c>max_tokens</c> checked against the model's context window, and what of it fits
/// after the prompt. Caches, token lists and reservations are sized from the fitted figure, never from the raw request.</summary>
public static class ReplyBudget
{
    /// <summary>Refuses a <paramref name="maxTokens"/> below 1 (no request means "no limit").</summary>
    /// <exception cref="HartsyInferenceException">The limit is 0 or negative.</exception>
    public static void RequirePositive(int maxTokens)
    {
        if (maxTokens < 1)
            throw new HartsyInferenceException($"max_tokens must be at least 1; got {maxTokens}.");
    }

    /// <summary>The reply tokens a request may generate after <paramref name="promptTokens"/>: <paramref name="maxTokens"/>, cut to what the
    /// <paramref name="contextWindow"/> still holds, so a reply ends at the window instead of reserving past it.</summary>
    /// <exception cref="HartsyInferenceException">The limit is below 1 or over the window, or the prompt already fills the window.</exception>
    public static int Fit(int maxTokens, int promptTokens, int contextWindow)
    {
        RequirePositive(maxTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(promptTokens);
        ArgumentOutOfRangeException.ThrowIfLessThan(contextWindow, 1);
        if (maxTokens > contextWindow)
            throw new HartsyInferenceException($"max_tokens {maxTokens:N0} is over this model's context window of {contextWindow:N0} tokens; ask for at most {contextWindow:N0}.");
        long room = (long)contextWindow - promptTokens;
        if (room < 1)
            throw new HartsyInferenceException($"The prompt's {promptTokens:N0} tokens fill this model's context window of {contextWindow:N0}; no room is left for a reply.");
        return (int)Math.Min(maxTokens, room);
    }
}
