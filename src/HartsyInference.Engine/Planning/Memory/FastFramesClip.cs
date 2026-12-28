using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.FastFrames;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The released decoder produces four pixel frames per latent, discarding three from the first group.</summary>
internal static class FastFramesClip
{
    internal static int Latents(int frames)
    {
        if (frames < 1 || frames > FastFramesRecipe.MaxFrames || (frames - 1) % 4 != 0)
            throw new ArgumentOutOfRangeException(nameof(frames));
        return (frames - 1) / 4 + 1;
    }

    internal static HostVideoBudget Estimate(int frames, bool cpu, FastFramesTransformer transformer, bool offload,
        FastFramesPixelDecoderConfig? decoder = null)
    {
        FastFramesConfig config = FastFramesRecipe.ConfigFor(transformer.Width);
        int tokens = checked((config.LatentHeight / 2) * (config.LatentWidth / 2));
        // The archive profile validates the 1x2x2 patch. CPU attention stores its F32 branches unchanged.
        if (!cpu) return Budget(config, frames, null);
        int latents = Latents(frames);
        long rows = FrameKvCache.EstimateBytes(transformer.Layers, latents, tokens, transformer.Width, DType.F32);
        long staging = offload ? FrameKvCache.OffloadedDeviceBytes(latents, tokens, transformer.Width, DType.F32) : 0;
        long history = decoder is null ? 0 : FastFramesPipeline.DecoderHistoryBytes(decoder, tokens, latents);
        return Budget(config, frames, checked(rows + staging), history);
    }

    internal static HostVideoBudget Budget(FastFramesConfig config, int frames, long? rows, long history = 0)
    {
        int latents = Latents(frames);
        const long rgb = 3L * FastFramesRecipe.OutputWidth * FastFramesRecipe.OutputHeight;
        const long decoded = 4 * rgb * sizeof(float);
        const long prompt = (long)WanVideoRecipe.TokenLength * FastFramesRecipe.TextDim * sizeof(float);
        // RolloutCore copies the final F32 tensor while its source and clean latent are live. GenerateCore
        // converts to RGB8 only after disposing the tensor. All earlier RGB frames remain in the recipe.
        long previous = frames == 1 ? 0 : (frames - 4) * rgb;
        long output = checked((long)config.FrameValues * sizeof(float) + Math.Max(previous + 2 * decoded, frames * rgb + decoded));
        return new HostVideoBudget(frames, latents, rows, output, prompt) { DecoderHistoryBytes = history };
    }
}
