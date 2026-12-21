namespace HartsyInference.Audio.Pipelines;

/// <summary>What a YuE2 run produced stage by stage: the exact tokens and latents, so a later run can start from them and give the same song.</summary>
public sealed record Yue2Stages
{
    /// <summary>The score the run used as text; null when planning was off.</summary>
    public string? ScoreText { get; init; }

    /// <summary>The score's exact token ids. Encoding <see cref="ScoreText"/> again can give other ids than the ones the model wrote.</summary>
    public int[] ScoreIds { get; init; } = [];

    /// <summary>The planner stopped at its token limit.</summary>
    public bool ScoreTruncated { get; init; }

    /// <summary>The semantic codec ids, 0 up to the codec size, one per 25 Hz frame; null before that stage.</summary>
    public int[]? Codec { get; init; }

    /// <summary>The semantic pass stopped at its token budget.</summary>
    public bool SemanticTruncated { get; init; }

    /// <summary>The song length the semantic pass was allowed, in seconds.</summary>
    public double BudgetSeconds { get; init; }

    /// <summary>The acoustic latents, frame-major <c>[frames, latent width]</c>; null before that stage.</summary>
    public float[]? Latents { get; init; }
}
