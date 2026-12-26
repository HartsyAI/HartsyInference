using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Planning;

/// <summary>Full-file SHA-256 values from the engine's artifact inspection, never request fields.</summary>
internal sealed record LoxiEditHashes(string High, string Low, string Vae, string Context);

/// <summary>Offline Loxi-Edit metadata only. This does not register a recipe or authorize execution.
/// A future resolver must bind the inspected files and recheck their stamps before loading.</summary>
internal sealed record LoxiEditPlan(
    LoxiEditHashes Artifacts, int Width, int Height, double Fps, int Frames, int TrailingFrames,
    int Chunks, int TokensPerFrame, long HistoryBytes)
{
    // Soul-AILab BF16 experts and Wan2.1_VAE.pth, plus the pinned DeepBeepMeep context candidate.
    // See docs/Research/LOXI_EDIT_ARCHITECTURE.md. The context still needs comparison with the Git blob.
    internal static readonly LoxiEditHashes Pinned = new(
        "44448b5587802054b9d4e183ac39677591a1e243b25a64d7cb715a6a3c09d416",
        "4dfdbd832ac4d2eaa2900cd0dc03e42f3a3d8e74d7a11b386b1dec543326203a",
        "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981",
        "ceb694fb86b7dcca4acf7e97ad4ab75c12fb5a8d03cd923fe3d62045d20da93d");

    private static readonly WanVideoConfig Config = WanVideoConfig.T2V_1_3B;

    internal int Steps => LoxiChunkSampler.Steps;

    /// <summary>Use the probed frame count unless a shorter prefix was requested. Preserve fractional
    /// source FPS. HistoryBytes covers persistent F32 K/V only, excluding weights, codec and workspaces.</summary>
    internal static (LoxiEditPlan? Plan, VideoPlanIssue? Error) Resolve(VideoRequest request,
        FfmpegProcessDecoder.StreamInfo source, LoxiEditHashes artifacts)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(artifacts);
        if (request.ReferenceImages is not [ImageData image] || image.Width <= 0 || image.Height <= 0 ||
            image.Rgb is null || (long)image.Width * image.Height > int.MaxValue / 3 ||
            image.Rgb.Length != image.Width * image.Height * 3 || image.Alpha is not null)
            return Reject("reference", nameof(request.ReferenceImages), "Supply one RGB24 reference image without a mask.");
        if (request.DrivingVideo?.Data is not { Length: > 0 } || source.Width <= 0 || source.Height <= 0 ||
            !double.IsFinite(source.Fps) || source.Fps <= 0)
            return Reject("driving", nameof(request.DrivingVideo), "Supply a driving clip with valid dimensions and frame rate.");
        if (request.Fps is int fps && fps != source.Fps)
            return Reject("fps", nameof(request.Fps), "Loxi preserves the source frame rate.");
        if (request.Steps is int steps && steps != LoxiChunkSampler.Steps)
            return Reject("steps", nameof(request.Steps), "Loxi requires exactly four sampling steps per chunk.");
        if (!string.IsNullOrWhiteSpace(request.Prompt) || !string.IsNullOrWhiteSpace(request.NegativePrompt))
            return Reject("prompt", nameof(request.Prompt), "Loxi uses fixed editing context and accepts no prompts.");
        if (!Supported(request))
            return Reject("controls", "request", "Only a reference image, driving clip, size, frame count and seed are supported.");

        int requested = request.Frames ?? source.FrameCount;
        if (requested < 5 || requested > source.FrameCount)
            return Reject("frames", nameof(request.Frames), "Request at least five frames within the driving clip.");
        (int frames, int trailing) = LoxiClipPipeline.Plan(requested);
        int chunks = (frames - 1) / 4;
        int width = request.Width ?? source.Width;
        int height = request.Height ?? source.Height;
        if (width <= 0 || height <= 0 || (width | height) % 16 != 0)
            return Reject("grid", "size", "Choose positive output dimensions divisible by 16.");
        long tokens = (long)(width / 16) * (height / 16);
        if (tokens > int.MaxValue / 8 / Config.InnerDim || tokens > int.MaxValue / 5 / Config.FfnDim)
            return Reject("grid", "size", "The requested grid exceeds the Wan window tensor limit.");

        if (!Matches(artifacts.High, Pinned.High))
            return Reject("expert_high", nameof(artifacts.High), "Expected the pinned high-noise Loxi expert.");
        if (!Matches(artifacts.Low, Pinned.Low))
            return Reject("expert_low", nameof(artifacts.Low), "Expected the pinned low-noise Loxi expert.");
        if (!Matches(artifacts.Vae, Pinned.Vae))
            return Reject("vae", nameof(artifacts.Vae), "Expected the pinned Wan 2.1 codec.");
        if (!Matches(artifacts.Context, Pinned.Context))
            return Reject("context", nameof(artifacts.Context), "Expected the pinned Loxi editing context.");

        long history = LoxiAttentionCache.RetainedBytes(Config, (int)tokens, chunks, DType.F32);
        return (new LoxiEditPlan(Pinned, width, height, source.Fps, frames, trailing, chunks, (int)tokens, history), null);
    }

    // Explicit allowlist so a future VideoRequest control cannot silently change the editing contract.
    private static bool Supported(VideoRequest request) =>
        request.Extra is { Count: 0 } && request == new VideoRequest
        {
            Prompt = request.Prompt,
            NegativePrompt = request.NegativePrompt,
            ReferenceImages = request.ReferenceImages,
            DrivingVideo = request.DrivingVideo,
            Width = request.Width,
            Height = request.Height,
            Frames = request.Frames,
            Fps = request.Fps,
            Steps = request.Steps,
            Seed = request.Seed,
            Extra = request.Extra,
        };

    private static bool Matches(string actual, string expected) =>
        string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase);

    private static (LoxiEditPlan?, VideoPlanIssue?) Reject(string code, string field, string message) =>
        (null, new VideoPlanIssue
        {
            Code = "video.loxi." + code, Field = field, Message = message, Severity = VideoPlanIssueSeverity.Error,
        });
}
