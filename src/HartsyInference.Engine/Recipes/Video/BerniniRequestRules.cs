using System.Net;
using System.Text.RegularExpressions;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Bernini-R's request rules, from the reference's <c>data_utils.py</c>, <c>pipeline.py</c>, <c>prompt_enhancer.py</c> and
/// <c>gradio_demo.py</c>: the task, its prompt sentence, media sampling and sizes, source ids and guidance chain.</summary>
internal static partial class BerniniRequestRules
{
    /// <summary>Media sizes are multiples of this: the VAE's 8x compression times the 2x2 patch.</summary>
    internal const int SizeStride = 16;

    /// <summary>The largest source id the model saw in training.</summary>
    internal const int MaxTrainedSourceId = 5;

    private const int FrameFactor = 4;
    private const float VideoScale = 1.25f, ImageScale = 4.5f, LowNoiseScale = 0.8f;

    /// <summary>The task <paramref name="request"/> asks for at <paramref name="frames"/> output frames.</summary>
    internal static BerniniTask TaskFor(VideoRequest request, int frames)
    {
        int videos = request.ReferenceVideos?.Count ?? 0, images = request.ReferenceImages?.Count ?? 0;
        if (videos > 0)
            return images > 0 ? BerniniTask.VideoEditWithReferences : videos > 1 ? BerniniTask.VideoInsertion : BerniniTask.VideoEdit;
        if (request.InitImage is not null) return BerniniTask.ImageEdit;
        if (images > 0) return frames == 1 ? BerniniTask.ReferenceToImage : BerniniTask.ReferenceToVideo;
        return frames == 1 ? BerniniTask.TextToImage : BerniniTask.TextToVideo;
    }

    /// <summary>Why a request cannot run, or null.</summary>
    internal static string? Refusal(VideoRequest request, int frames)
    {
        bool hasReferences = request.ReferenceVideos is { Count: > 0 } || request.ReferenceImages is { Count: > 0 };
        if (request.InitImage is null) return null;
        if (hasReferences)
            return "Bernini-R takes an init image on its own, as the picture to edit. Pass further pictures and videos as references only.";
        return frames == 1 ? null
            : "Bernini-R does not start a clip on an init image. Pass it as a reference image to make a video from it, or set frames to 1 to edit it.";
    }

    /// <summary>The sentence the reference puts before the prompt. It is part of the conditioning the model was trained with.</summary>
    internal static string PromptPrefix(BerniniTask task) => "You are a helpful assistant specialized in " + task switch
    {
        BerniniTask.TextToImage => "text-to-image generation.",
        BerniniTask.TextToVideo => "text-to-video generation.",
        BerniniTask.ImageEdit => "image editing.",
        BerniniTask.ReferenceToImage => "subject-to-image generation.",
        BerniniTask.ReferenceToVideo => "subject-to-video generation.",
        BerniniTask.VideoEdit => "video editing.",
        BerniniTask.VideoEditWithReferences => "video editing with reference.",
        BerniniTask.VideoInsertion => "ads insertion.",
        _ => throw new ArgumentOutOfRangeException(nameof(task), task, null),
    };

    /// <summary>The text the encoder gets: the task sentence and the cleaned prompt, with nothing between them.</summary>
    internal static string BuildPrompt(BerniniTask task, string prompt) =>
        PromptPrefix(task) + WhitespaceRun().Replace(WebUtility.HtmlDecode(WebUtility.HtmlDecode(prompt)), " ").Trim();

    /// <summary>The size a source is resized to: long edge at most <paramref name="maxLongEdge"/>, never enlarged, sides on the
    /// <see cref="SizeStride"/> grid (<c>MaxLongEdgeMinShortEdgeResize</c>).</summary>
    internal static (int Width, int Height) FitSize(int width, int height, int maxLongEdge)
    {
        double scale = Math.Max(Math.Min((double)maxLongEdge / Math.Max(width, height), 1.0), 1.0 / Math.Min(width, height));
        (int fitWidth, int fitHeight) = (Snap(width, scale), Snap(height, scale));
        int longEdge = Math.Max(fitWidth, fitHeight);
        if (longEdge > maxLongEdge)
        {
            scale = (double)maxLongEdge / longEdge;
            (fitWidth, fitHeight) = (Snap(fitWidth, scale), Snap(fitHeight, scale));
        }
        return (fitWidth, fitHeight);
    }

    private static int Snap(int side, double scale) =>
        Math.Max(SizeStride, (int)Math.Round(Math.Round(side * scale) / SizeStride) * SizeStride);

    /// <summary>The negative prompt a request runs with: its own, or the model's default when it gives none.</summary>
    internal static string NegativePrompt(VideoRequest request) =>
        string.IsNullOrWhiteSpace(request.NegativePrompt) ? WanVideoRecipe.DefaultNegativePrompt : request.NegativePrompt;

    /// <summary>Refuses one expert of the A14B pair on its own: it denoises only its half of the steps.</summary>
    internal static void RequireBothExperts(int innerDim, string checkpointPath, string? lowNoisePath)
    {
        if (innerDim == WanVideoConfig.T2V_A14B.InnerDim && lowNoisePath is null)
            throw new InvalidOperationException(
                $"'{checkpointPath}' is one expert of the Bernini-R A14B pair. Give the high-noise file as the model and the low-noise file as the swap model.");
    }

    /// <summary>The source frames a clip is sampled at: <c>4k + 1</c> of them at <paramref name="targetFps"/>, at most
    /// <paramref name="maxFrames"/> (<c>smart_video_nframes</c>). A short source gives a short clip, of at least five frames unless
    /// <paramref name="maxFrames"/> is smaller.</summary>
    internal static int[] SampleFrames(int totalFrames, double sourceFps, int targetFps, int maxFrames)
    {
        if (totalFrames < 1 || !(sourceFps > 0) || double.IsInfinity(sourceFps))
            throw new ArgumentException($"The source video has no frames to sample: {totalFrames} frame(s) at {sourceFps} fps.", nameof(totalFrames));
        int count = (int)Math.Floor(totalFrames / sourceFps * targetFps / FrameFactor) * FrameFactor + 1;
        count = Math.Max(count, FrameFactor + 1);
        int span = sourceFps == targetFps ? totalFrames / FrameFactor * FrameFactor + 1 : totalFrames;
        int kept = Math.Min(count, maxFrames / FrameFactor * FrameFactor + 1);
        int[] indices = new int[kept];
        for (int i = 0; i < kept; i++)
            indices[i] = Math.Clamp((int)Math.Round((double)i * (span - 1) / (count - 1)), 0, totalFrames - 1);
        return indices;
    }

    /// <summary>Source ids for <paramref name="count"/> streams: 1, 2, 3, ..., or spread evenly over the trained range when there are
    /// more streams than it holds.</summary>
    internal static float[] SourceIds(int count)
    {
        float[] ids = new float[count];
        for (int i = 0; i < count; i++)
            ids[i] = count > MaxTrainedSourceId ? 1f + i * (MaxTrainedSourceId - 1f) / (count - 1) : i + 1;
        return ids;
    }

    /// <summary>The guidance chain of <paramref name="task"/> over the encoded streams, in the order the sequence joins them. A text
    /// scale of 1 or less runs the fully conditioned forward alone, which is what a guidance-distilled LoRA needs.</summary>
    internal static WanInContextGuidance BuildGuidance(BerniniTask task, IReadOnlyList<Core.Tensors.Tensor> videos,
        IReadOnlyList<Core.Tensors.Tensor> images, float textScale)
    {
        float[] ids = SourceIds(videos.Count + images.Count);
        WanContextLatent[] all = [.. videos.Concat(images).Select((latent, i) => new WanContextLatent(latent, ids[i]))];
        if (textScale <= 1f)
            return new WanInContextGuidance { Branches = [new WanGuidanceBranch(all, true, 1f)] };

        WanContextLatent[] none = [];
        switch (task)
        {
            case BerniniTask.ReferenceToImage or BerniniTask.ReferenceToVideo:
                return new WanInContextGuidance
                {
                    Branches = [new(none, false, 1f), new(all, false, ImageScale), new(all, true, textScale)],
                    Projected = true, LowNoiseScale = LowNoiseScale,
                };
            case BerniniTask.VideoEditWithReferences:
                WanContextLatent[] source = [all[0]];
                return new WanInContextGuidance
                {
                    Branches = [new(none, false, 1f), new(source, false, VideoScale), new(all, false, ImageScale), new(all, true, textScale)],
                    LowNoiseScale = LowNoiseScale,
                };
            default:
                return new WanInContextGuidance
                {
                    Branches = [new(all, false, 1f), new(all, true, textScale)],
                    Projected = task != BerniniTask.ImageEdit, LowNoiseScale = LowNoiseScale,
                };
        }
    }

    [GeneratedRegex(@"\s+")]
    private static partial Regex WhitespaceRun();
}
