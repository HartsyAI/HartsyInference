using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Endpoints;

/// <summary>Preview a local checkpoint using the native text request or workload dimensions.</summary>
public sealed class MemoryPlanRequest
{
    /// <summary>Local model path or catalog id.</summary>
    public required string Model { get; init; }

    /// <summary>Explicit checkpoint location on the server.</summary>
    public string? ModelPath { get; init; }

    /// <summary>Workload type, defaulting to text.</summary>
    public Modality Modality { get; init; } = Modality.Text;

    /// <summary>Built-in speech voice. Omit for the selected model's default.</summary>
    public string? Voice { get; init; }

    /// <summary>Optional utterance for estimating Kyutai speech decode memory.</summary>
    public string? SpeechText { get; init; }

    /// <summary>BiRefNet operation, Matting or BackgroundRemoval. Omit for the default matte.</summary>
    public VisionMode? VisionMode { get; init; }

    /// <summary>SAM 3 score threshold for matching a cached runner.</summary>
    public double? Threshold { get; init; }

    /// <summary>Requested music duration in seconds. Null uses the recipe default.</summary>
    public double? Duration { get; init; }

    /// <summary>Music guidance scale. A null value uses the model default.</summary>
    public double? CfgScale { get; init; }

    /// <summary>Whether transcription also runs the speaker encoder.</summary>
    public bool Diarization { get; init; }

    /// <summary>Text request including optional device, context and memory controls.</summary>
    public TextRequest? Request { get; init; }

    /// <summary>Memory policy when the nested request has none.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Image and video generation overrides.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Ming-Image Ling encoder and optional VAE path. The VAE path only identifies the cached pipeline.</summary>
    public ComponentOverrides? Components { get; init; }

    /// <summary>Generated width for image and video requests.</summary>
    public int? Width { get; init; }

    /// <summary>Generated height for image and video requests.</summary>
    public int? Height { get; init; }

    /// <summary>Frame count or the model default.</summary>
    public int? Frames { get; init; }

    /// <summary>Mesh grid resolution. Omit or pass zero to use the model default.</summary>
    public int? GridResolution { get; init; }

    /// <summary>Initial image width for Wan image-to-video planning.</summary>
    public int? InitWidth { get; init; }

    /// <summary>Initial image height for Wan image-to-video planning.</summary>
    public int? InitHeight { get; init; }

    /// <summary>Wan resolution mode, matching the video generation request.</summary>
    public string? VideoResolution { get; init; }

    /// <summary>Low-noise expert used by a Wan video request.</summary>
    public string? VideoSwapModel { get; init; }

    /// <summary>Batch size.</summary>
    public int Batch { get; init; } = 1;

    /// <summary>Convert the HTTP envelope to the engine's estimate input without guessing missing geometry.</summary>
    internal MemoryEstimateRequest ToEstimate()
    {
        if (Modality is not (Modality.Text or Modality.Image or Modality.Video or Modality.Mesh or Modality.Vision
            or Modality.Embedding or Modality.Transcribe or Modality.Music or Modality.LiveMusic or Modality.Speech or Modality.Fx))
            throw new ArgumentException($"Memory previews are unavailable for {Modality}.");
        if (Voice is not null && Modality != Modality.Speech)
            throw new ArgumentException("Voice requires a speech preview.");
        if (SpeechText is not null && Modality != Modality.Speech)
            throw new ArgumentException("speechText requires a speech preview.");
        if (VisionMode is { } mode && (Modality != Modality.Vision ||
            mode is not (Engine.Requests.VisionMode.Matting or Engine.Requests.VisionMode.BackgroundRemoval)))
            throw new ArgumentException("visionMode requires a BiRefNet vision preview with Matting or BackgroundRemoval.");
        if (Modality == Modality.Speech && ModelPath is not null)
            throw new ArgumentException("Speech previews use a catalog selector. Omit the checkpoint path.");
        if (Modality != Modality.Text && Request is not null)
            throw new ArgumentException("Only a text preview accepts request.");
        if (Request?.Memory is not null && Memory is not null)
            throw new ArgumentException("Specify memory once, either in request or at the top level.");
        if (Request?.Vram is not null && Vram is not null)
            throw new ArgumentException("Specify vram once, either in request or at the top level.");
        if (Diarization && Modality != Modality.Transcribe)
            throw new ArgumentException("Diarization requires a transcription preview.");
        if (Modality == Modality.Transcribe && ModelPath is not null)
            throw new ArgumentException("Transcription uses a catalog selector such as whisper:tiny. Omit the checkpoint path.");
        if (Modality is Modality.Image or Modality.Video or Modality.Vision && (Width is null || Height is null))
            throw new ArgumentException("Image, video and vision previews require width and height.");
        if (Components is { } components && (Modality != Modality.Image || string.IsNullOrWhiteSpace(components.Ling)
            || (components.Vae is not null && string.IsNullOrWhiteSpace(components.Vae))
            || components != new ComponentOverrides { Ling = components.Ling, Vae = components.Vae }))
            throw new ArgumentException("Ming-Image previews accept only a components.ling path and an optional components.vae path.");
        if (VideoSwapModel is not null && (Modality != Modality.Video || string.IsNullOrWhiteSpace(VideoSwapModel)))
            throw new ArgumentException("videoSwapModel requires a video preview and a low-noise model path.");
        if (GridResolution is not null && (Modality != Modality.Mesh || GridResolution < 0))
            throw new ArgumentException("gridResolution requires a mesh preview and a nonnegative resolution.");
        if (Width is <= 0 || Height is <= 0 || Frames is <= 0 || Batch <= 0)
            throw new ArgumentException("Preview dimensions and batch must be positive.");
        TextRequest? text = Request is null ? null : Request with { Memory = Request.Memory ?? Memory, Vram = Request.Vram ?? Vram };
        return new MemoryEstimateRequest(Width ?? 1, Height ?? 1, Frames, Batch, text?.Vram ?? Vram)
        {
            Text = text,
            Components = Components,
            Memory = text?.Memory ?? Memory,
            Voice = Voice,
            SpeechText = SpeechText,
            VisionMode = VisionMode,
            Threshold = Threshold,
            GridResolution = GridResolution ?? 0,
            VideoSwapModel = VideoSwapModel,
            VideoInput = VideoInputGeometry.Create(Modality, InitWidth, InitHeight, VideoResolution),
            Diarization = Diarization,
            Duration = Duration,
            CfgScale = CfgScale,
        };
    }
}
