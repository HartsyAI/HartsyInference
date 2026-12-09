using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Packed-sequence row counts for MiniMax-H3's two-stage VRAM pre-flight. Stage (a) runs before any
/// conditioning is encoded and bounds the sequence from request metadata alone; stage (b) runs after conditioning and
/// text encoding and measures the exact layout <see cref="MiniMaxH3Pipeline.Generate"/> is about to build.</summary>
/// <remarks>No encoder, decoder or subprocess runs here. Sizes the request does not carry (a reference video's
/// dimensions and length, an audio clip's duration) are bounded only by caps the pipeline enforces, or else by a
/// stated assumption — and a bound that rests on an assumption is reported as such, so the caller can warn on it and
/// leave the refusal to the exact stage.</remarks>
internal static class MiniMaxH3SequenceBound
{
    /// <summary>Pixels per latent cell on H/W.</summary>
    private const int VaeSpatialRatio = 16;

    /// <summary>Pixel area one packed video row covers: a 2x2 latent patch over the 16x VAE.</summary>
    private const int PixelsPerPackedRow = VaeSpatialRatio * 2 * VaeSpatialRatio * 2;

    /// <summary>The fixed allowance the pre-flight used for every non-target row before it could count them. Stage (a)
    /// never refuses a sequence longer than this one did, so no request that passed the old check fails the new one
    /// before its rows are actually known.</summary>
    internal const int LegacyNonTargetAllowance = 512;

    /// <summary>Extra label tokens allowed per reference-video block. Block timestamps of a shorter clip can render
    /// with different digits than the bound clip's (<c>1.0</c> against <c>1.2</c>), and byte-level BPE need not
    /// split them the same way.</summary>
    private const int TimestampLabelSlack = 2;

    /// <summary>Stage (a)'s result. <see cref="LowerRows"/> is a sequence length the request cannot come in under;
    /// <see cref="UpperRows"/> one it cannot exceed while every entry of <see cref="Assumptions"/> holds.</summary>
    internal sealed record EarlyBound(int TargetRows, int LowerRows, int UpperRows, IReadOnlyList<string> Assumptions)
    {
        /// <summary>True when the upper bound rests only on caps the pipeline enforces.</summary>
        public bool Certain => Assumptions.Count == 0;
    }

    /// <summary>Rows of the denoised target itself: the video latent grid plus both audio channels.</summary>
    internal static int TargetRows(int width, int height, int frames) =>
        MiniMaxH3Geometry.VideoLatentFrames(frames) * FrameRows(width, height)
        + MiniMaxH3Geometry.AudioLatentFrames(frames) * 2;

    /// <summary>Stage (a): bounds the packed sequence from request metadata.</summary>
    /// <param name="request">The request as <c>GenerateOnce</c> receives it (driving audio already applied).</param>
    /// <param name="width">Snapped generation width.</param>
    /// <param name="height">Snapped generation height.</param>
    /// <param name="frames">Aligned frame count.</param>
    /// <param name="guided">Whether CFG runs the unconditional branch, whose layout carries the negative text.</param>
    /// <param name="textLength">Length of the built text presentation for a prompt and its conditions; the pipeline
    /// passes <see cref="MiniMaxH3TextEncoding.Build(ModelAssets.Tokenizers.Qwen2Tokenizer, string, IReadOnlyList{MiniMaxH3TextEncoding.Condition}?, bool)"/>.</param>
    /// <param name="visionTokens">Merged vision tokens for an image of (height, width), or null when the text encoder
    /// has no vision tower; the block then counts one token per packed row, which is what the processor yields on a
    /// 32-pixel canvas.</param>
    internal static EarlyBound Early(VideoRequest request, int width, int height, int frames, bool guided,
        Func<string, IReadOnlyList<MiniMaxH3TextEncoding.Condition>?, int> textLength,
        Func<int, int, int>? visionTokens)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(textLength);
        int target = TargetRows(width, height, frames);
        int latentT = MiniMaxH3Geometry.VideoLatentFrames(frames);
        int targetAudioT = MiniMaxH3Geometry.AudioLatentFrames(frames);
        int frameRows = FrameRows(width, height);
        List<string> assumptions = [];
        // Presentation order matches GenerateOnce: keyframes shown to the vision tower, then references in
        // EncodeReferences' order (images, videos with their soundtrack label first, standalone audio). Ordinals are
        // part of the label text, so the order changes the token count.
        List<MiniMaxH3TextEncoding.Condition> conditions = [];
        long conditionRows = 0;
        int videoBlocks = 0;

        foreach (ImageData? legacy in new[] { request.InitImage, request.VideoEndFrame })
        {
            if (legacy is null)
            {
                continue;
            }
            conditionRows += frameRows;
            conditions.Add(ImageCondition(Tokens(visionTokens, height, width)));
        }
        foreach (VideoGuide guide in request.Guides ?? [])
        {
            // A guide clip must fit inside the target from its anchor, so it never spans more latent frames than the
            // target; an audio guide is cropped to the target's remaining audio.
            if (guide.Image is not null)
            {
                conditionRows += frameRows;
            }
            else if (guide.Video is not null)
            {
                conditionRows += (long)latentT * frameRows;
            }
            if (guide.Audio is not null)
            {
                conditionRows += targetAudioT * 2L;
            }
        }

        VideoReferenceSizing sizing = request.ReferenceSizing ?? VideoReferenceSizing.Native;
        int imageIndex = 0;
        foreach (ImageData image in request.ReferenceImages ?? [])
        {
            imageIndex++;
            (int tw, int th) = MiniMaxH3RecipePipeline.ReferenceCanvas(image.Width, image.Height, width, height, sizing);
            conditionRows += ReferenceImageRows(tw, th);
            conditions.Add(ImageCondition(Tokens(visionTokens, th, tw)));
        }
        int videoIndex = 0;
        foreach (ReferenceVideo video in request.ReferenceVideos ?? [])
        {
            videoIndex++;
            // Kept frames are min(decoded, target) snapped down, so the clip never outlasts the target. Its canvas is
            // capped at the target area under MatchTarget; Native follows the source aspect, which is unknown here.
            long area = sizing == VideoReferenceSizing.MatchTarget ? (long)width * height : NativeCanvasAreaBound;
            if (sizing != VideoReferenceSizing.MatchTarget)
            {
                assumptions.Add($"reference video {videoIndex} is no wider or taller than 4:1");
            }
            int rowsPerFrame = checked((int)(area / PixelsPerPackedRow));
            conditionRows += (long)latentT * rowsPerFrame;
            if (video.Audio is not null)
            {
                assumptions.Add($"reference video {videoIndex}'s soundtrack is no longer than the target");
                conditionRows += targetAudioT * 2L;
                conditions.Add(MiniMaxH3TextEncoding.Audio());
            }
            int sampled = MiniMaxH3Geometry.RefVideoSampleIndices(frames).Count;
            conditions.Add(MiniMaxH3TextEncoding.Video(sampled, Math.Max(1, rowsPerFrame)));
            videoBlocks += (sampled + 1) / 2;
        }
        int audioIndex = 0;
        foreach (AudioClip _ in request.ReferenceAudios ?? [])
        {
            audioIndex++;
            assumptions.Add($"reference audio {audioIndex} is no longer than the target");
            conditionRows += targetAudioT * 2L;
            conditions.Add(MiniMaxH3TextEncoding.Audio());
        }

        // The prompt is the presentation's last segment and is tokenized on its own, so the bare prompt's length is a
        // floor under the conditioned one. The unconditional branch is plain text and its length is exact.
        int textLower = textLength(request.Prompt, null);
        int textUpper = conditions.Count == 0
            ? textLower
            : textLength(request.Prompt, conditions) + videoBlocks * TimestampLabelSlack;
        int negative = guided ? textLength(MiniMaxH3RecipePipeline.NegativePromptText(request.NegativePrompt), null) : 0;
        int lower = checked(target + Math.Max(textLower, negative));
        int upper = checked((int)(target + Math.Max(textUpper, negative) + conditionRows));
        return new EarlyBound(target, lower, upper, assumptions);
    }

    /// <summary>The sequence length stage (a) may refuse on: the bound's floor, but never more than the old fixed
    /// allowance, so a request that passed the old check is not refused before its rows are known.</summary>
    internal static int RefusalRows(EarlyBound? bound, int targetRows) =>
        Math.Min(bound?.LowerRows ?? int.MaxValue, targetRows + LegacyNonTargetAllowance);

    /// <summary>Stage (b): the exact sequence <see cref="MiniMaxH3Pipeline.Generate"/> will run — the longer of the
    /// conditional layout and, under CFG, the unconditional one.</summary>
    internal static int Exact(MiniMaxH3GenerationRequest request, int textLength, int? negativeTextLength) =>
        MiniMaxH3Pipeline.PackedSequenceLength(request, textLength, negativeTextLength);

    /// <summary>Packed rows per latent frame of the target canvas.</summary>
    private static int FrameRows(int width, int height) =>
        (height / VaeSpatialRatio / 2) * (width / VaeSpatialRatio / 2);

    /// <summary>Rows of a reference image block, with each latent axis padded to the 2x2 patch as the layout does.</summary>
    private static int ReferenceImageRows(int canvasWidth, int canvasHeight) =>
        (canvasHeight / VaeSpatialRatio + 1) / 2 * ((canvasWidth / VaeSpatialRatio + 1) / 2);

    private static int Tokens(Func<int, int, int>? visionTokens, int height, int width)
    {
        if (visionTokens is not null)
        {
            try
            {
                return visionTokens(height, width);
            }
            catch (InvalidOperationException)
            {
                // No vision tower: the encode refuses the image later; the bound needs a positive count meanwhile.
            }
        }
        return Math.Max(1, (int)((long)width * height / PixelsPerPackedRow));
    }

    private static MiniMaxH3TextEncoding.Condition ImageCondition(int visionTokens) =>
        MiniMaxH3TextEncoding.Image(Math.Max(1, visionTokens));

    /// <summary>Largest Native reference-video canvas over source aspects up to 4:1, plus one 32-pixel grid cell on
    /// each axis for the nearest-grid rounding <see cref="MiniMaxH3Geometry.RefVideoCanvas"/> applies to sources
    /// smaller than the trained canvas.</summary>
    internal static readonly long NativeCanvasAreaBound = ComputeNativeCanvasAreaBound();

    private static long ComputeNativeCanvasAreaBound()
    {
        long max = 0;
        const int steps = 400;
        for (int i = -steps; i <= steps; i++)
        {
            double aspect = Math.Pow(4.0, i / (double)steps);
            int sourceWidth = (int)(4096 * Math.Sqrt(aspect));
            int sourceHeight = (int)(4096 / Math.Sqrt(aspect));
            (int w, int h) = MiniMaxH3Geometry.RefVideoCanvas(sourceWidth, sourceHeight);
            max = Math.Max(max, (long)(w + MiniMaxH3Geometry.CanvasMultiple) * (h + MiniMaxH3Geometry.CanvasMultiple));
        }
        return max;
    }
}
