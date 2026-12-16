namespace HartsyInference.LLM.Sampling;

/// <summary>Configuration for autoregressive token sampling: temperature, top-k, top-p (nucleus), min-p, and repetition penalty, plus the RNG seed and a greedy toggle.</summary>
public sealed record SamplingOptions
{
    /// <summary>Logit scaling divisor applied before softmax; 1.0 leaves logits unchanged.</summary>
    public float Temperature { get; init; } = 1.0f;

    /// <summary>Keeps only the highest-scoring tokens; 0 disables the filter.</summary>
    public int TopK { get; init; } = 0;

    /// <summary>Nucleus cumulative-probability cutoff; 1.0 disables the filter.</summary>
    public float TopP { get; init; } = 1.0f;

    /// <summary>Drops tokens whose probability is below this fraction of the top token's probability; 0.0 disables the filter.</summary>
    public float MinP { get; init; } = 0.0f;

    /// <summary>Penalty applied to logits of previously generated tokens (HF convention); 1.0 disables the penalty.</summary>
    public float RepetitionPenalty { get; init; } = 1.0f;

    /// <summary>llama.cpp's <c>presence_penalty</c>: subtracted once from the logit of every token that appears in the penalty window,
    /// however often. 0 disables it.</summary>
    public float PresencePenalty { get; init; } = 0.0f;

    /// <summary>llama.cpp's <c>frequency_penalty</c>: subtracted from a token's logit once for each time it appears in the penalty
    /// window. 0 disables it.</summary>
    public float FrequencyPenalty { get; init; } = 0.0f;

    /// <summary>How many of the most recent generated tokens the repetition, presence and frequency penalties look at (llama.cpp's
    /// <c>penalty_last_n</c>). Negative looks at all of them; 0 turns the three penalties off.</summary>
    public int PenaltyLastN { get; init; } = -1;

    /// <summary>RNG seed for the multinomial draw; 0 falls back to a fixed reproducible constant.</summary>
    public ulong Seed { get; init; } = 0;

    /// <summary>When true, always selects the argmax token and ignores every other setting.</summary>
    public bool Greedy { get; init; } = false;

    /// <summary>True when a penalty needs the generated-token history on the host: a presence or frequency penalty, or a repetition
    /// penalty over a window. The on-device decode graphs keep only a whole-history repetition penalty, so a request with this set takes
    /// the host sampler.</summary>
    public bool HasHostPenalty => PresencePenalty != 0.0f || FrequencyPenalty != 0.0f || (RepetitionPenalty != 1.0f && PenaltyLastN >= 0);

    /// <summary>When true, every generated token is masked so only syntactically-valid JSON can be produced (see <see cref="JsonGrammarStep"/>) — a hard structural constraint that still applies even when <see cref="Greedy"/> is true, unlike <see cref="Temperature"/>/<see cref="TopK"/>/etc.</summary>
    public bool JsonMode { get; init; } = false;

    /// <summary>When set to a non-empty literal (e.g. <c>"&lt;tool_call&gt;"</c>), grammar masking (see <see cref="SentinelJsonGrammarStep"/>) activates only for the span starting right after this text is emitted, deactivating once that JSON value completes; if <see cref="JsonMode"/> is also set, it wins and this is ignored.</summary>
    public string? JsonModeSentinel { get; init; } = null;

    /// <summary>True if either JSON constraint is active — the single check call sites use to gate an incompatible fast path (CUDA-graph decode, speculative decode) on "some form of JSON masking is live".</summary>
    public bool HasJsonConstraint => JsonMode || !string.IsNullOrEmpty(JsonModeSentinel);

    /// <summary>Default sampling options (all filters disabled, stochastic draw at temperature 1.0).</summary>
    public static SamplingOptions Default { get; } = new();

    /// <summary>Convenience preset that selects the most likely token deterministically.</summary>
    public static SamplingOptions GreedyPreset => new() { Greedy = true };
}
