using System.Globalization;
using System.Text.Json;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Vision.Rmbg;

namespace HartsyInference.Engine.Features;

/// <summary>The image-to-orbit half of the H3-Image-to-Splat ComfyUI pack (tazmannner/H3-Image-to-Splat, workflow
/// <c>1_image_to_fullsphere_splat.json</c>, Ring 1 "Eye-Level 360"): a MiniMax-H3 FL2VA orbit whose first and last frame are the
/// same grey-void still, then a BiRefNet matte of every frame. It adds no model code: the video service runs H3 and the vision
/// service runs BiRefNet-matting. The splat stages of the pack (VGGT camera solve, 3DGS training, the guided rings rendered from
/// a coarse splat) are not here.
/// <para>Two steps differ from upstream. Upstream makes the grey-void still with a MiniMax-H3-Image edit; the engine's H3-Image
/// recipe has no edit path yet, so the still is the input composited on mid-grey through its BiRefNet matte
/// (<see cref="RmbgBackgroundRemover.CompositeOnGray(ReadOnlySpan{float}, ReadOnlySpan{byte}, int, int)"/>). Upstream samples
/// with the <c>beta57</c> schedule; the H3 video pipeline runs its own joint audio-video schedule only, so the orbit uses that.
/// The canvas follows upstream's 1.0 MP scaling and is then held to H3's area cap (<see cref="MiniMaxH3Geometry.ClampToMaxArea"/>).</para></summary>
public static class H3SplatOrbit
{
    private const string H3FamilyId = "minimax-h3";

    /// <summary>The preset name the CLI takes.</summary>
    public const string PresetId = "h3-splat-orbit";

    /// <summary>The Ring 1 prompt of the upstream workflow, verbatim (node 28).</summary>
    public const string Prompt = "integrated_multimodal_description: [Shot 1] One continuous unbroken camera move, filmed in exactly the "
        + "same visual style, colours, and soft shadowless lighting as the opening frame. The subject of the opening frame is frozen in "
        + "time like a museum statue, suspended motionless in an empty, featureless flat mid-grey void with no floor, no horizon, and "
        + "no shadows. Only the camera moves: starting at the opening front view, it circles smoothly 360 degrees around the subject at "
        + "steady eye level — passing their right side, their back, their left side, and arriving cleanly back at the exact "
        + "opening view. Sharp focus throughout.\n\noverall_soundscape: Quiet, still studio air.\n\nnon_diegetic_music: None.";

    /// <summary>Frames of the orbit (upstream length 124, on H3's 17k + 5 grid).</summary>
    public const int Frames = 124;

    /// <summary>Denoising steps (upstream BasicScheduler).</summary>
    public const int Steps = 20;

    /// <summary>Classifier-free guidance scale (upstream CFGGuider).</summary>
    public const float Cfg = 1f;

    /// <summary>Video sigma shift (upstream MiniMaxH3SigmaShift).</summary>
    public const float FlowShift = 12f;

    /// <summary>Audio sigma shift (upstream MiniMaxH3SigmaShift).</summary>
    public const float AudioFlowShift = 3f;

    /// <summary>Playback rate of the orbit, H3's native rate.</summary>
    public const int Fps = 24;

    /// <summary>Area the still is scaled to before the orbit, in megapixels of 1024 x 1024 (upstream ImageScaleToTotalPixels).</summary>
    public const double Megapixels = 1.0;

    /// <summary>The grid both canvas axes are rounded onto (upstream resolution_steps).</summary>
    public const int ResolutionSteps = 32;

    /// <summary>The catalog id of the matter: the engine's BiRefNet checkpoint (upstream uses BiRefNet-general).</summary>
    public const string MattingModelId = VisionService.BiRefNetMattingId;

    /// <summary>The canvas upstream generates at for a still of this size: ComfyUI's ImageScaleToTotalPixels, which scales the area
    /// to <see cref="Megapixels"/> and rounds each axis (half to even, as Python's <c>round</c>) onto <see cref="ResolutionSteps"/>.</summary>
    public static (int Width, int Height) UpstreamCanvas(int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        double scale = Math.Sqrt(Megapixels * 1024 * 1024 / ((double)width * height));
        int w = (int)Math.Round(width * scale / ResolutionSteps, MidpointRounding.ToEven) * ResolutionSteps;
        int h = (int)Math.Round(height * scale / ResolutionSteps, MidpointRounding.ToEven) * ResolutionSteps;
        return (Math.Max(ResolutionSteps, w), Math.Max(ResolutionSteps, h));
    }

    /// <summary>The canvas the engine generates at: <see cref="UpstreamCanvas"/> held to H3's area cap. A 2:3 still is 832 x 1248
    /// upstream and 800 x 1216 here.</summary>
    public static (int Width, int Height) Canvas(int width, int height)
    {
        (int w, int h) = UpstreamCanvas(width, height);
        return MiniMaxH3Geometry.ClampToMaxArea(w, h);
    }

    /// <summary>The nominal camera of every frame: an even eye-level sweep from the input view (frame 0) to the input view again
    /// (the last frame, which the end keyframe pins).</summary>
    public static IReadOnlyList<H3OrbitView> Cameras(int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        H3OrbitView[] views = new H3OrbitView[frames];
        for (int i = 0; i < frames; i++)
        {
            double azimuth = frames == 1 ? 0.0 : 360.0 * i / (frames - 1);
            views[i] = new H3OrbitView(i, azimuth, 0.0);
        }
        return views;
    }

    /// <summary>Fills every setting the caller left unset with the preset's, and pins both keyframes to <paramref name="still"/>.
    /// Settings the caller did set are kept.</summary>
    /// <exception cref="ArgumentException">The request already carries an end frame, which the orbit owns.</exception>
    public static VideoRequest Apply(VideoRequest request, ImageData still)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(still);
        if (request.VideoEndFrame is not null)
            throw new ArgumentException("The orbit preset ends on its own first frame; it takes no separate end frame.", nameof(request));
        (int width, int height) = Canvas(still.Width, still.Height);
        return request with
        {
            Prompt = string.IsNullOrWhiteSpace(request.Prompt) ? Prompt : request.Prompt,
            Width = request.Width ?? width,
            Height = request.Height ?? height,
            Frames = request.Frames ?? Frames,
            Steps = request.Steps ?? Steps,
            CfgScale = request.CfgScale ?? Cfg,
            FlowShift = request.FlowShift ?? FlowShift,
            AudioFlowShift = request.AudioFlowShift ?? AudioFlowShift,
            Fps = request.Fps ?? Fps,
            InitImage = still,
            VideoEndFrame = still,
        };
    }

    /// <summary>The still both keyframes use: <paramref name="input"/> composited on mid-grey through its matte, the stand-in for
    /// upstream's grey-void edit.</summary>
    public static async Task<ImageData> VoidStillAsync(IVisionService vision, ModelSpec matter, ImageData input, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        float[] matte = await MatteAsync(vision, matter, input, cancel).ConfigureAwait(false);
        byte[] rgb = RmbgBackgroundRemover.CompositeOnGray(matte, input.Rgb, input.Width, input.Height);
        return new ImageData { Rgb = rgb, Width = input.Width, Height = input.Height };
    }

    /// <summary>Why <paramref name="profile"/> cannot run the orbit, or null when it can: the preset's settings are those of the dense
    /// MiniMax-H3 FL2VA base model, so a Ref2VA or text-only checkpoint, a distilled one with its own schedule, a sparse-attention
    /// one, or a checkpoint the engine cannot identify is refused.</summary>
    public static string? ProfileRefusal(VideoModelProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        if (!string.Equals(profile.FamilyId, H3FamilyId, StringComparison.Ordinal))
            return $"--preset {PresetId} runs MiniMax-H3 FL2VA; '{profile.DisplayName}' is a {profile.FamilyId} model.";
        if (profile.Task != VideoTaskFamily.Fl2Va)
        {
            return $"--preset {PresetId} needs a MiniMax-H3 FL2VA checkpoint (first and last frame); '{profile.DisplayName}' plans as "
                + $"{profile.Task}. An unrecognised build can be bound to FL2VA with a profile sidecar.";
        }
        if (profile.Acceleration != VideoAccelerationKind.None || profile.Attention != VideoAttentionKind.Dense)
        {
            return $"--preset {PresetId} uses the dense base model's 20-step schedule; '{profile.DisplayName}' is a "
                + $"{profile.Acceleration} / {profile.Attention} build with its own sampling.";
        }
        return null;
    }

    /// <summary>Throws unless <paramref name="matter"/> names a matting checkpoint that is on disk, so a run never generates the orbit
    /// and then fails at its first matte.</summary>
    /// <exception cref="FileNotFoundException">The BiRefNet-matting checkpoint is not installed.</exception>
    public static void RequireMatter(ModelSpec matter)
    {
        ArgumentNullException.ThrowIfNull(matter);
        if (matter.LocalPath is null || !File.Exists(matter.LocalPath))
        {
            throw new FileNotFoundException($"--preset {PresetId} mattes every frame with {MattingModelId}, which is not installed "
                + $"('hartsy pull {MattingModelId}' fetches it).", matter.LocalPath);
        }
    }

    /// <summary>Generates the orbit: plans the request and refuses a model that is not the dense H3 FL2VA one
    /// (<see cref="ProfileRefusal"/>) before anything loads, makes the still (<see cref="VoidStillAsync"/> unless
    /// <paramref name="voidPrep"/> is false), then runs H3 through <paramref name="video"/>. The frames are not matted here
    /// (<see cref="MatteFramesAsync"/>), so a caller can write them first.</summary>
    /// <param name="releaseBetweenStages">Called after the still and after the generation, so the matter and the H3 models are
    /// never resident together (the engine's <see cref="IInferenceEngine.FreeMemory"/>); null keeps everything loaded.</param>
    public static async Task<H3SplatOrbitResult> GenerateAsync(IVideoPlanningService planning, IVideoService video, ModelSpec videoModel,
        IVisionService vision, ModelSpec matter, VideoRequest request, ImageData input, bool voidPrep = true,
        Action? releaseBetweenStages = null, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(planning);
        ArgumentNullException.ThrowIfNull(video);
        ArgumentNullException.ThrowIfNull(vision);
        ArgumentNullException.ThrowIfNull(input);
        RequireMatter(matter);
        VideoPlan plan = await planning.PlanAsync(videoModel, Apply(request, input), cancel).ConfigureAwait(false);
        // A plan with no hashed checkpoint failed before it could identify one (a missing file, say): that error says more.
        if (plan.Profile.ArtifactSha256 is null)
            plan.ThrowIfInvalid();
        if (ProfileRefusal(plan.Profile) is { } refusal)
            throw new NotSupportedException(refusal);
        plan.ThrowIfInvalid();
        ImageData still = voidPrep ? await VoidStillAsync(vision, matter, input, cancel).ConfigureAwait(false)
            : new ImageData { Rgb = input.Rgb, Width = input.Width, Height = input.Height };
        if (voidPrep)
        {
            releaseBetweenStages?.Invoke();
        }
        VideoGenerationResult generated = await video.GenerateAsync(videoModel, Apply(request, still), progress, cancel).ConfigureAwait(false);
        releaseBetweenStages?.Invoke();
        return new H3SplatOrbitResult(still, generated, Cameras(generated.Frames.Count));
    }

    /// <summary>Writes <c>still.png</c> and <c>cameras.json</c> into <paramref name="directory"/>, the run folder that holds the RGB
    /// frames. Returns the paths written.</summary>
    public static IReadOnlyList<string> WriteOrbitFiles(H3SplatOrbitResult result, string directory)
    {
        ArgumentNullException.ThrowIfNull(result);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        IReadOnlyList<VideoFrame> frames = result.Generated.Frames;
        string stillPath = Path.Combine(directory, "still.png");
        File.WriteAllBytes(stillPath, PngEncoder.Encode(result.Still.Rgb, result.Still.Width, result.Still.Height));
        string camerasPath = Path.Combine(directory, "cameras.json");
        (int width, int height) = frames.Count == 0 ? (0, 0) : (frames[0].Width, frames[0].Height);
        File.WriteAllText(camerasPath, CamerasJson(result.Cameras, width, height));
        return [stillPath, camerasPath];
    }

    /// <summary>Mattes every frame and writes it with its matte as alpha to <c>rgba/frame_NNNN.png</c> under
    /// <paramref name="directory"/>, numbered as the RGB frames are, as soon as it is matted, so a failure keeps the frames
    /// before it. Returns the number of frames written.</summary>
    public static async Task<int> MatteFramesAsync(IVisionService vision, ModelSpec matter, IReadOnlyList<VideoFrame> frames, string directory,
        IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(vision);
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        Directory.CreateDirectory(Path.Combine(directory, "rgba"));
        for (int i = 0; i < frames.Count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            VideoFrame frame = frames[i];
            ImageData image = new() { Rgb = frame.Rgb, Width = frame.Width, Height = frame.Height };
            byte[] alpha = RmbgBackgroundRemover.AlphaToBytes(await MatteAsync(vision, matter, image, cancel).ConfigureAwait(false));
            File.WriteAllBytes(Path.Combine(directory, FramePath(i)), PngEncoder.Encode(frame.Rgb, alpha, frame.Width, frame.Height));
            progress?.Report(new StepPreview { Step = i + 1, TotalSteps = frames.Count });
        }
        return frames.Count;
    }

    /// <summary>The camera file: the convention, the frame size, and one entry per frame naming its RGBA file.</summary>
    public static string CamerasJson(IReadOnlyList<H3OrbitView> cameras, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(cameras);
        H3OrbitCameraEntry[] entries = new H3OrbitCameraEntry[cameras.Count];
        for (int i = 0; i < entries.Length; i++)
        {
            H3OrbitView view = cameras[i];
            entries[i] = new H3OrbitCameraEntry(view.Frame, FramePath(view.Frame), Math.Round(view.AzimuthDegrees, 6), view.ElevationDegrees);
        }
        H3OrbitCameraFile document = new(PresetId, "nominal: the angles the orbit prompt asks for, not cameras solved from the frames",
            "azimuth_deg 0 = the input view, increasing as the camera passes the subject's right side (90), back (180) and left "
            + "side (270); elevation_deg 0 = eye level", width, height, entries);
        return JsonSerializer.Serialize(document, H3OrbitCameraJsonContext.Default.H3OrbitCameraFile);
    }

    /// <summary>The RGBA file of frame <paramref name="index"/>, relative to the run folder and numbered as the RGB frames are.</summary>
    private static string FramePath(int index) => string.Create(CultureInfo.InvariantCulture, $"rgba/frame_{index + 1:D4}.png");

    private static async Task<float[]> MatteAsync(IVisionService vision, ModelSpec matter, ImageData image, CancellationToken cancel)
    {
        VisionResult result = await vision.RunAsync(matter, new VisionRequest { Mode = VisionMode.Matting, Image = image }, cancel)
            .ConfigureAwait(false);
        float[] matte = result.Matte?.Data ?? throw new InvalidOperationException($"{MattingModelId} returned no matte.");
        if (matte.Length != (long)image.Width * image.Height)
            throw new InvalidOperationException($"{MattingModelId} returned a {matte.Length}-value matte for a {image.Width}x{image.Height} image.");
        return matte;
    }
}
