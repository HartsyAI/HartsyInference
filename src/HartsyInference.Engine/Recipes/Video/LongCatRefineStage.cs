using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines.LongCat;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The 720p refinement of a base LongCat-Video clip (<c>generate_refine</c>, meituan-longcat/LongCat-Video @ 58eb336;
/// <c>numerics.longcatRefine</c>): the decoded frames are resized to the 720p bucket of their size and doubled in time, encoded,
/// mixed with noise, denoised for five block-sparse steps with the refinement LoRA, decoded and cropped to twice the frames. An
/// image-to-video run conditions the refinement on its init image too.</summary>
internal static class LongCatRefineStage
{
    /// <summary>The reference demo's threshold (<c>t_thresh</c>) and base step count.</summary>
    internal const float Threshold = 0.5f;
    internal const int BaseSteps = 50;

    /// <summary>The segment number of the refinement's noise: the generation itself is segment 0.</summary>
    internal const int NoiseSegment = 1;

    /// <summary>The refined frames and their size. <paramref name="parts"/> carries the refinement LoRA's gate, which is on for the
    /// denoise only.</summary>
    internal static (byte[][] Frames, int Width, int Height) Run(IBackend backend, LongCatVideoPipeline pipeline, LongCatParts parts,
        byte[][] frames, int width, int height, ImageData? initImage, LongCatPrompt prompt, int seed, float shift,
        Action<GenerationProgress>? progress, CancellationToken cancel)
    {
        AdjunctGate gate = parts.RefinementGate
            ?? throw new InvalidOperationException("The pipeline was built without the refinement LoRA (numerics.longcatRefine).");
        LongCatRefinePlan plan = LongCatRefinePlan.For(frames.Length, initImage is null ? 0 : 1);
        (int outHeight, int outWidth) = LongCatRefineClip.Size(height, width);
        int latentFrames = plan.LatentFrames;
        int latentHeight = outHeight / LongCatRecipeSupport.SpatialCompressionFactor;
        int latentWidth = outWidth / LongCatRecipeSupport.SpatialCompressionFactor;
        Logs.Info($"[LongCatRefineStage] {frames.Length} frames {width}x{height} to {plan.UpsampledFrames} at {outWidth}x{outHeight}: "
            + $"{latentFrames} latent frames ({plan.CondLatents} conditioning).");

        (float[] latent, float[]? condition) = LongCatRecipeSupport.WithWeightsPlaced(parts.Encoder.EnumerateWeights(),
            backend.PreloadWeights, backend.FreeWeights, () =>
            {
                float[] encoded;
                using (Tensor clip = LongCatRefineClip.Build(backend, frames, height, width, plan, outHeight, outWidth))
                    encoded = Encode(backend, parts, clip);
                if (initImage is null)
                    return (encoded, (float[]?)null);
                // The condition is the init image at the refined size, repeated over the padded condition frames.
                byte[] image = FeatureImaging.ResizeRgb24Lanczos(initImage, outWidth, outHeight);
                using Tensor repeated = VideoRecipeUtils.TileRgbToClip(image, outWidth, outHeight, plan.ConditionFrames);
                return (encoded, Encode(backend, parts, repeated));
            }, backend.TrimMemoryPool);
        cancel.ThrowIfCancellationRequested();

        // Another seed than the generation's, whose noise the draw would otherwise repeat from its first value on.
        float[] noise = LongCatRecipeSupport.SegmentNoise(NoiseSegment, unchecked(seed + 1), parts.Channels, latentFrames, latentHeight,
            latentWidth);
        float[] refined;
        using (gate.Enable(1f))
        {
            refined = LongCatRecipeSupport.RunDenoiseStreamed(backend, parts.Dit,
                () => LongCatRecipeSupport.OpenDenoiseStream(backend, parts, "longcat-video-refine",
                    LongCatRecipeSupport.TokenCount(latentFrames, latentHeight, latentWidth)),
                onStep => pipeline.Refine(new LongCatRefineRun(parts.Channels, latentFrames, latentHeight, latentWidth, latent, noise,
                    prompt, plan.CondLatents, condition, BaseSteps, shift, Threshold, OnProgress: onStep, Cancel: cancel)).Latents,
                progress);
        }
        cancel.ThrowIfCancellationRequested();

        byte[][] decoded = LongCatRecipeSupport.DecodeFrames(backend, parts.Decoder, refined, parts.Channels, latentFrames,
            latentHeight, latentWidth);
        byte[][] cropped = decoded[plan.FrontFrames..(plan.FrontFrames + plan.UpsampledFrames)];
        return (cropped, outWidth, outHeight);
    }

    /// <summary>The normalized latent of a clip, on the host; the clip is rounded to BF16 first, as the reference's VAE reads it.</summary>
    private static float[] Encode(IBackend backend, LongCatParts parts, Tensor clip)
    {
        using Tensor latent = LongCatRecipeSupport.EncodeClipAsBf16(backend, parts.Encoder, clip, parts.Channels);
        using Tensor host = VideoRecipeUtils.HostCopy(latent);
        return host.AsReadOnlySpan<float>().ToArray();
    }
}
