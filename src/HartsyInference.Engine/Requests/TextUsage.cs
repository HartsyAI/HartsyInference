using System.Text.Json.Serialization;

namespace HartsyInference.Engine.Requests;

/// <summary>Token accounting of a finished text request; the draft counts are zero when speculative decoding was off.</summary>
public readonly record struct TextUsage(
    int PromptTokens, int CompletionTokens, int CachedPromptTokens = 0, int DraftAccepted = 0, int DraftProposed = 0)
{
    /// <summary>Prefill wall time in milliseconds: from the prompt's ids reaching the model to the first sampled token (the time to first
    /// token on the model, without templating, tokenizing or a queue wait); 0 when the path did not time it. For an image request it also
    /// counts the image's encoding by its vision tower.</summary>
    public double PrefillMilliseconds { get; init; }

    /// <summary>Decode wall time in milliseconds (the tokens after the first); 0 when the path did not time it.</summary>
    public double DecodeMilliseconds { get; init; }

    /// <summary>True when the reply ended inside a tool call that never closed (the token limit cut it): that call's text was returned as the end of
    /// the answer, not as a call. The request log and the API's <c>timings</c> name it <c>tool_call_truncated</c>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool ToolCallTruncated { get; init; }

    /// <summary>Prompt tokens the prefill ran: the prompt less the tokens a reused prefix supplied (<see cref="CachedPromptTokens"/>).</summary>
    public int EvaluatedPromptTokens => Math.Max(0, PromptTokens - CachedPromptTokens);

    /// <summary>Prompt tokens processed per second of prefill (<see cref="EvaluatedPromptTokens"/>); zero when the prefill was not timed.</summary>
    public double PromptTokensPerSecond => PerSecond(EvaluatedPromptTokens, PrefillMilliseconds);

    /// <summary>Completion tokens per second of decode: the tokens after the first, which <see cref="DecodeMilliseconds"/> covers; zero when the
    /// decode was not timed.</summary>
    public double DecodeTokensPerSecond => PerSecond(Math.Max(0, CompletionTokens - 1), DecodeMilliseconds);

    /// <summary>Tokens per second over <paramref name="milliseconds"/>; zero for an unset or zero duration, never infinity.</summary>
    public static double PerSecond(int tokens, double milliseconds) => milliseconds > 0 ? tokens * 1000.0 / milliseconds : 0;
}
