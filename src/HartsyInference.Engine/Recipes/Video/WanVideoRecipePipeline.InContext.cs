using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Video.Encoding;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The Bernini-R branch of the Wan recipe pipeline: turns a request's media into in-context streams and picks the task's
/// prompt sentence and guidance.</summary>
public sealed partial class WanVideoRecipePipeline
{
    /// <summary>True when the checkpoint is Bernini-R, which every request runs through the in-context path.</summary>
    internal bool InContext { get; init; }

    private VideoGenerationResult GenerateInContext(VideoRequest request, VideoEffectiveSettings settings,
        IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        if (BerniniRequestRules.Refusal(request, settings.Frames) is string refusal) throw new NotSupportedException(refusal);
        BerniniTask task = BerniniRequestRules.TaskFor(request, settings.Frames);
        int maxLongEdge = Math.Max(settings.Width, settings.Height);
        int frames = settings.Frames;
        (int width, int height) = VideoRecipeUtils.ResolveResolution(settings, BerniniRequestRules.SizeStride);

        string negativePrompt = BerniniRequestRules.NegativePrompt(request);

        List<Tensor> videos = [], images = [];
        Tensor? promptEmbeds = null, negativeEmbeds = null;
        try
        {
            (promptEmbeds, negativeEmbeds) = EncodeWeightedPrompts(BerniniRequestRules.BuildPrompt(task, request.Prompt),
                negativePrompt);

            try
            {
                foreach (ReferenceVideo reference in request.ReferenceVideos ?? [])
                {
                    using Tensor clip = DecodeSource(reference.Video, settings.Fps, maxLongEdge, settings.Frames, cancel);
                    // The edit has the size and length of the video it edits.
                    if (videos.Count == 0) (frames, height, width) = ((int)clip.Shape[2], (int)clip.Shape[3], (int)clip.Shape[4]);
                    videos.Add(_pipeline.EncodeContextClip(clip));
                    cancel.ThrowIfCancellationRequested();
                }
                foreach (ImageData image in request.InitImage is null ? request.ReferenceImages ?? [] : [request.InitImage])
                {
                    using Tensor still = ResizeSource(image, maxLongEdge);
                    if (task == BerniniTask.ImageEdit) (height, width) = ((int)still.Shape[3], (int)still.Shape[4]);
                    images.Add(_pipeline.EncodeContextClip(still));
                    cancel.ThrowIfCancellationRequested();
                }
            }
            finally
            {
                _pipeline.ReleaseContextEncoder();
            }

            Logs.Info($"[Bernini-R] {task}: {frames} frame(s) at {width}x{height}, {videos.Count} video(s), {images.Count} image(s).");
            VideoGenerationRequest inner = new WanVideoGenerationRequest
            {
                // The target grid alone cannot establish spare room beside the variable reference streams.
                DenoiserWorkspaceBytes = request.Memory?.VramLimitBytes is not null ? 0L : null,
                Prompt = request.Prompt, NegativePrompt = negativePrompt, Width = width, Height = height,
                Steps = settings.Steps, CfgScale = settings.CfgScale, Seed = RecipeRequestMapper.MapSeed(request.Seed),
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request), FlowShift = settings.FlowShift,
            };
            (byte[][] rgb, int outWidth, int outHeight, int _) = _pipeline.GenerateInContext(promptEmbeds, negativeEmbeds, inner, frames,
                BerniniRequestRules.BuildGuidance(task, videos, images, settings.CfgScale), RecipeProgressAdapter.Create(progress, cancel));
            return VideoRecipeUtils.ToResult(rgb, outWidth, outHeight, request);
        }
        finally
        {
            foreach (Tensor latent in videos.Concat(images)) latent.Dispose();
            promptEmbeds?.Dispose();
            negativeEmbeds?.Dispose();
        }
    }

    /// <summary>Samples a source video at <paramref name="fps"/> and resizes the frames it keeps, as a clip in [-1, 1].</summary>
    internal static Tensor DecodeSource(VideoClip video, int fps, int maxLongEdge, int maxFrames, CancellationToken cancel)
    {
        (List<byte[]> frames, int sourceWidth, int sourceHeight) = FfmpegProcessDecoder
            .DecodeSelectedAsync(video.Data, video.Format, (count, sourceFps) => BerniniRequestRules.SampleFrames(count, sourceFps, fps, maxFrames), cancel)
            .GetAwaiter().GetResult();
        (int width, int height) = BerniniRequestRules.FitSize(sourceWidth, sourceHeight, maxLongEdge);
        for (int i = 0; i < frames.Count; i++) frames[i] = Resize(frames[i], sourceWidth, sourceHeight, width, height);
        return VideoRecipeUtils.PackRgbFramesToClip(frames, width, height);
    }

    private static Tensor ResizeSource(ImageData image, int maxLongEdge)
    {
        (int width, int height) = BerniniRequestRules.FitSize(image.Width, image.Height, maxLongEdge);
        return VideoRecipeUtils.RgbToReferenceTensor(Resize(image.Rgb, image.Width, image.Height, width, height), width, height);
    }

    private static byte[] Resize(byte[] rgb, int sourceWidth, int sourceHeight, int width, int height)
    {
        if (sourceWidth == width && sourceHeight == height) return rgb;
        byte[] resized = new byte[checked(width * height * 3)];
        Resample.BicubicPil8(rgb, sourceWidth, sourceHeight, 3, resized, width, height);
        return resized;
    }
}
