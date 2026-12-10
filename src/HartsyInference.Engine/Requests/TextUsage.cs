namespace HartsyInference.Engine.Requests;

/// <summary>Token accounting of a finished text request; the draft counts are zero when speculative decoding was off.</summary>
public readonly record struct TextUsage(
    int PromptTokens, int CompletionTokens, int CachedPromptTokens = 0, int DraftAccepted = 0, int DraftProposed = 0)
{
    /// <summary>Prefill wall time in milliseconds: the prompt up to the first sampled token, so also the time to first token; 0 when the
    /// path did not time it.</summary>
    public double PrefillMilliseconds { get; init; }

    /// <summary>Decode wall time in milliseconds (the tokens after the first); 0 when the path did not time it.</summary>
    public double DecodeMilliseconds { get; init; }

    /// <summary>Prompt tokens processed per second of prefill; zero when the prefill was not timed.</summary>
    public double PromptTokensPerSecond => PerSecond(PromptTokens - CachedPromptTokens, PrefillMilliseconds);

    /// <summary>Completion tokens per second of decode; zero when the decode was not timed.</summary>
    public double DecodeTokensPerSecond => PerSecond(CompletionTokens, DecodeMilliseconds);

    /// <summary>Tokens per second over <paramref name="milliseconds"/>; zero for an unset or zero duration, never infinity.</summary>
    public static double PerSecond(int tokens, double milliseconds) => milliseconds > 0 ? tokens * 1000.0 / milliseconds : 0;
}
