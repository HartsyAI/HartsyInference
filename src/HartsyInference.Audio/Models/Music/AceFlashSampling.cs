using HartsyInference.Audio.Sampling;

namespace HartsyInference.Audio.Models.Music;

/// <summary>How one stage of the ACE Music V1 Flash language model draws its tokens. The order is upstream's: the stage's vocabulary, the windowed repetition penalty over the
/// stage's own tokens, the temperature, top-k, then top-p against what top-k left.</summary>
/// <remarks>That is vLLM's rule, which upstream's app uses on CUDA, and its MLX backend's (<c>acemusic/backend/mlx/sampled_round.py</c>, <c>truncate</c>). Its PyTorch
/// fallback (<c>acemusic/backend/pytorch/lm_transformers.py</c>) describes the same rule but measures top-p against the whole distribution, which cuts less.</remarks>
public sealed record AceFlashSampling
{
    public float Temperature { get; init; } = 1f;

    public int TopK { get; init; }

    public float TopP { get; init; }

    /// <summary>A token's logit is multiplied (when negative) or divided (when positive) by this once for every time it is in the window; 1 is off.</summary>
    public float RepetitionPenalty { get; init; } = 1f;

    /// <summary>How many of the stage's last tokens the penalty counts; 0 is off.</summary>
    public int PenaltyWindow { get; init; }

    /// <summary>The release's settings for the plan.</summary>
    public static AceFlashSampling Plan { get; } = new() { TopK = 30, TopP = 0.9f };

    /// <summary>The release's settings for the score.</summary>
    public static AceFlashSampling Score { get; } =
        new() { Temperature = 0.7f, TopK = 30, TopP = 0.9f, RepetitionPenalty = 1.005f, PenaltyWindow = 100 };

    /// <summary>The release's settings for the music tokens.</summary>
    public static AceFlashSampling Music { get; } = new() { TopK = 100, TopP = 0.95f, RepetitionPenalty = 1.2f, PenaltyWindow = 50 };

    internal bool Penalizes => RepetitionPenalty > 1f && PenaltyWindow > 0;

    /// <summary>Refuses settings outside the ranges upstream takes.</summary>
    public void Validate()
    {
        if (!(Temperature is >= 0.05f and <= 2f)) throw new ArgumentOutOfRangeException(nameof(Temperature), Temperature, "The temperature must be in [0.05, 2].");
        if (TopK is < 1 or > 1000) throw new ArgumentOutOfRangeException(nameof(TopK), TopK, "top_k must be in [1, 1000].");
        if (!(TopP is >= 0.01f and <= 1f)) throw new ArgumentOutOfRangeException(nameof(TopP), TopP, "top_p must be in [0.01, 1].");
        if (!(RepetitionPenalty is >= 1f and <= 2f)) throw new ArgumentOutOfRangeException(nameof(RepetitionPenalty), RepetitionPenalty, "The repetition penalty must be in [1, 2].");
        if (PenaltyWindow is < 0 or > 100) throw new ArgumentOutOfRangeException(nameof(PenaltyWindow), PenaltyWindow, "The penalty window must be in [0, 100].");
    }

    /// <summary>Draws one token id. <paramref name="logits"/> covers the ids from <paramref name="firstId"/> on, already limited to what the stage may write, and is overwritten.</summary>
    internal int Draw(Span<float> logits, int firstId, IReadOnlyList<int> history, ref uint rng)
    {
        if (Penalizes) Audio.Sampling.RepetitionPenalty.ApplyWindow(logits, Recent(history), PenaltyWindow, RepetitionPenalty, firstId);
        return firstId + NucleusSampler.Draw(logits, logits.Length, Temperature, TopK, TopP, ref rng, topPOverTopK: true);
    }

    private int[] Recent(IReadOnlyList<int> history)
    {
        int[] recent = new int[Math.Min(history.Count, PenaltyWindow)];
        for (int i = 0; i < recent.Length; i++) recent[i] = history[history.Count - recent.Length + i];
        return recent;
    }
}
