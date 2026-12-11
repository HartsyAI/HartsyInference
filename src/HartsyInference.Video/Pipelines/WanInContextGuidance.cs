using HartsyInference.Diffusion.Models.Denoisers;

namespace HartsyInference.Video.Pipelines;

/// <summary>One forward of an in-context guidance step.</summary>
/// <param name="Context">The streams this forward sees; empty for none. Passes that see the same streams should share one list.</param>
/// <param name="UsesPrompt">True for the prompt, false for the negative prompt.</param>
/// <param name="Scale">How far the step moves along this forward's difference from the one before it. Unused on the first.</param>
public readonly record struct WanGuidanceBranch(IReadOnlyList<WanContextLatent> Context, bool UsesPrompt, float Scale);

/// <summary>How <see cref="WanVideoPipeline.GenerateInContext"/> guides a step: a chain of forwards, each adding a condition to the
/// one before it, folded by <see cref="Diffusion.Utilities.ChainedGuidance"/>. One branch means no guidance.</summary>
public sealed record WanInContextGuidance
{
    /// <summary>The chain, base first.</summary>
    public required IReadOnlyList<WanGuidanceBranch> Branches { get; init; }

    /// <summary>Whether the chain folds with adaptive projected guidance instead of plain differences.</summary>
    public bool Projected { get; init; }

    /// <summary>Projected guidance: the weight of a difference's part parallel to its prediction.</summary>
    public float Eta { get; init; } = 0.5f;

    /// <summary>Projected guidance: the largest norm a latent frame's difference keeps.</summary>
    public float NormThreshold { get; init; } = 50f;

    /// <summary>Multiplies every scale while the low-noise expert of a two-expert model runs.</summary>
    public float LowNoiseScale { get; init; } = 1f;
}
