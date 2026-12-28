using HartsyInference.Diffusion.Requests;

namespace HartsyInference.Video.Pipelines;

/// <summary>Per-run allowance for Wan's optional cross-attention cache and denoiser activations together.
/// Null keeps the device-only check. Zero disables this cache when no workspace allowance is known.</summary>
internal sealed record WanVideoGenerationRequest : VideoGenerationRequest
{
    internal long? DenoiserWorkspaceBytes { get; init; }
}
