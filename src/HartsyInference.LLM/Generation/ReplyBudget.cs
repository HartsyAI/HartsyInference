using HartsyInference.Core.Exceptions;

namespace HartsyInference.LLM.Generation;

/// <summary>How many tokens a reply may take: a request's <c>max_tokens</c> cut to what the model's sequence still holds after the prompt.
/// Caches, token lists and reservations are sized from the fitted figure, never from the raw request.</summary>
/// <remarks>A limit past the window is cut, not refused, as llama.cpp's server does: clients commonly send the model's advertised context as
/// the limit, and the reply then ends at the window with a length stop. Only a prompt that leaves no room is refused. The routes that fit
/// a reply are the SSM pipeline and the Qwen4 image path; of the SSM models only Qwen4 reports a window (<c>ISsmModel.ContextWindow</c>), so
/// today the cut applies to Qwen4, and the transformer routes keep their own context checks.</remarks>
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
    /// <paramref name="sequenceTokens"/> a sequence holds leave after the prompt.</summary>
    /// <param name="declaredContext">The context the checkpoint declares, named in the refusal; the engine's own limit is named beside it
    /// when it is lower.</param>
    /// <exception cref="HartsyInferenceException">The limit is below 1, or the prompt already fills the sequence.</exception>
    public static int Fit(int maxTokens, int promptTokens, int sequenceTokens, int declaredContext)
    {
        RequirePositive(maxTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(promptTokens);
        ArgumentOutOfRangeException.ThrowIfLessThan(sequenceTokens, 1);
        long room = (long)sequenceTokens - promptTokens;
        if (room < 1)
            throw new HartsyInferenceException($"The prompt's {promptTokens:N0} tokens fill {Describe(sequenceTokens, declaredContext)}; "
                + "no room is left for a reply.");
        return (int)Math.Min(maxTokens, room);
    }

    /// <summary>One phrase naming the limit a sequence ran into, for refusals and the log line of a cut reply limit.</summary>
    public static string Describe(int sequenceTokens, int declaredContext) => sequenceTokens >= declaredContext
        ? $"this model's {declaredContext:N0}-token context"
        : $"the {sequenceTokens:N0} tokens the engine holds for one sequence of this model (its declared context is {declaredContext:N0})";
}
