using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

public sealed partial class WanVideoRecipePipeline
{
    private bool HasPrompt(string prompt, string negative) =>
        _cachedPromptEmbeds is not null && _cachedNegativeEmbeds is not null
        && string.Equals(prompt, _cachedPrompt, StringComparison.Ordinal)
        && string.Equals(negative, _cachedNegative, StringComparison.Ordinal);

    /// <summary>Both video entry points run here under the generation gate. A cached transformer can
    /// fit on the card but exceed a smaller request limit during the next upload or decode.</summary>
    private IDisposable? PrepareCappedPhases(VideoRequest request, int width, int height, int frames,
        string prompt, string negative, out long? denoiserWorkspaceBytes)
    {
        denoiserWorkspaceBytes = null;
        if (!_backend.Device.IsGpu || request.Memory?.VramLimitBytes is null) return null;
        bool concat = _config.InChannels > _config.VaeLatentChannels;
        if (_transformer2 is not null && !concat) return null;
        bool image = request.InitImage is not null || request.VideoEndFrame is not null;
        VramPolicy policy = VramPolicyRegistry.Resolve(_backend);
        long text = StageResidency.WeightBytes(_umt5.EnumerateWeights());
        if (image && _clipVision is not null)
            text = Math.Max(text, StageResidency.WeightBytes(_clipVision.EnumerateWeights()));
        long vae = _pipeline.DecoderBytes;
        if (image) vae = Math.Max(vae, StageResidency.WeightBytes(_vaeEncoder.EnumerateWeights()));
        MemoryEstimateRequest work = new(width, height, frames);
        long activation = WanVideoRecipe.ActivationBytes(work, _config.VaeTemporalCompression, _config.VaeSpatialCompression,
            _config.InnerDim, _config.PatchSize);
        denoiserWorkspaceBytes = activation;
        long denoiser = StageResidency.WeightBytes(_transformer.EnumerateWeights());
        if (_transformer2 is not null)
            denoiser = Math.Max(denoiser, StageResidency.WeightBytes(_transformer2.EnumerateWeights()));
        (bool BeforeText, bool BeforeVae)? release = RetentionPlan(request.Memory, policy, denoiser, text, vae, activation,
            WanVideoPipeline.WanVaeReserveBytes(frames, width, height, concat), expertSwap: _transformer2 is not null);
        if (release is not { } stages) return null;
        // A repeated plain prompt needs no upload. Image conditioning can still run CLIP or the VAE encoder.
        _pipeline.PrepareCappedPhases(stages.BeforeText && !HasPrompt(prompt, negative)
            || image && (stages.BeforeText || stages.BeforeVae));
        return stages.BeforeVae ? VramPolicyScope.Push(policy with { KeepResident = LeverState.Off }) : null;
    }

    internal static (bool BeforeText, bool BeforeVae)? RetentionPlan(MemoryPolicy memory, VramPolicy policy,
        long denoiser, long text, long vae, long activation, long decode, bool expertSwap = false)
    {
        if (memory.Retention == "keep") policy = policy with { KeepResident = LeverState.On };
        MemoryEstimate estimate = new()
        {
            FamilyId = "wan",
            Accuracy = MemoryEstimateAccuracy.Recipe,
            RetainDenoiser = !expertSwap && RecipeMemoryAdmission.RequiresDenoiserRetention(policy),
            Phases =
            [
                new(MemoryComponent.TextEncoder, text, CheckpointMemoryProfile.TextEncodeActivationBytes, 0, false),
                new(MemoryComponent.Denoiser, denoiser, activation, 0, false),
                new(MemoryComponent.Vae, vae, decode, 0, false),
            ],
        };
        return RecipeMemoryAdmission.RetentionPlan(estimate, policy, memory);
    }
}
