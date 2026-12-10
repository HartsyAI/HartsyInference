namespace HartsyInference.Engine.Requests;

/// <summary>Token accounting of a finished text request; the draft counts are zero when speculative decoding was off. The timings are
/// the request's prefill (the prompt up to the first sampled token, so also its time to first token) and decode (the tokens after it)
/// wall times; zero when the path did not time them.</summary>
public readonly record struct TextUsage(
    int PromptTokens, int CompletionTokens, int CachedPromptTokens = 0, int DraftAccepted = 0, int DraftProposed = 0,
    double PrefillMilliseconds = 0, double DecodeMilliseconds = 0)
{
    /// <summary>Prompt tokens processed per second of prefill; zero when the prefill was not timed.</summary>
    public double PromptTokensPerSecond => PerSecond(PromptTokens - CachedPromptTokens, PrefillMilliseconds);

    /// <summary>Completion tokens per second of decode; zero when the decode was not timed.</summary>
    public double DecodeTokensPerSecond => PerSecond(CompletionTokens, DecodeMilliseconds);

    /// <summary>Tokens per second over <paramref name="milliseconds"/>; zero for an unset or zero duration, never infinity.</summary>
    public static double PerSecond(int tokens, double milliseconds) => milliseconds > 0 ? tokens * 1000.0 / milliseconds : 0;
}
