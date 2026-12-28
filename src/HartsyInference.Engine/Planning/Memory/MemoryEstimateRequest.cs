using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Workload geometry and memory overrides for estimating a request before generation.</summary>
/// <param name="Width">Output width in pixels.</param>
/// <param name="Height">Output height in pixels.</param>
/// <param name="Frames">Output frame count; null takes the video family's own default (and 1 for a still image), so
/// a host that leaves the count to the recipe is estimated at the length the recipe will actually generate.</param>
/// <param name="Batch">Images or clips generated per forward.</param>
/// <param name="Vram">The same per-request overrides the generate request will carry, so the estimate is judged under
/// the policy the generation actually runs with. Null inherits the backend's policy.</param>
public readonly record struct MemoryEstimateRequest(int Width, int Height, int? Frames = null, int Batch = 1,
    VramOverrides? Vram = null)
{
    /// <summary>Vision operation to estimate. A BiRefNet preview assumes matting when omitted.</summary>
    public Requests.VisionMode? VisionMode { get; init; }

    /// <summary>Optional utterance for speech tokenization and cache sizing. Never included in diagnostics.</summary>
    public string? SpeechText { get; init; }

    /// <summary>Requested music duration in seconds. Null uses the recipe default.</summary>
    public double? Duration { get; init; }

    /// <summary>Music guidance scale. A null value uses the model default.</summary>
    public double? CfgScale { get; init; }

    /// <summary>Whether transcription also runs the speaker encoder.</summary>
    public bool Diarization { get; init; }

    /// <summary>Mesh grid resolution. Zero uses the model default, as in <see cref="Requests.MeshRequest.GridResolution"/>.</summary>
    public int GridResolution { get; init; }

    /// <summary>Text work to size. A missing request uses assumed defaults.</summary>
    public Requests.TextRequest? Text { get; init; }

    /// <summary>Image component overrides. Ming-Image uses Ling to size the selected text encoder.</summary>
    public Requests.ComponentOverrides? Components { get; init; }

    /// <summary>Dimensions of the initial image and the request's resolution mode, without any pixels.</summary>
    public VideoInputGeometry? VideoInput { get; init; }

    /// <summary>Optional low-noise Wan checkpoint, resolved as on VideoRequest. A missing override uses the catalog pair.</summary>
    public string? VideoSwapModel { get; init; }

    /// <summary>Both expert headers for this placement, shared between construction and generation.</summary>
    internal WanExpertPair? WanExperts { get; init; }

    /// <summary>Resource limits supplied with the estimate.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Speech voice when it selects the checkpoint. Omit to use the model's default.</summary>
    public string? Voice { get; init; }

    /// <summary>SAM 3 score threshold for matching a live runner. Null assumes the request default.</summary>
    public double? Threshold { get; init; }

    /// <summary>Roles this request can execute, after resolving the recipe and any per-request fallbacks.</summary>
    internal Core.Backends.PlacementConfig? EffectivePlacement { get; init; }

    /// <summary>Pixels processed per generation (width x height x frames x batch): a single monotone size measure, so
    /// two requests for the same model compare by one number — a larger workload never needs less memory. An unset
    /// frame count counts as one; compare workloads of requests resolved the same way.</summary>
    public long Workload =>
        (long)Math.Max(1, Width) * Math.Max(1, Height) * Math.Max(1, Frames ?? 1) * Math.Max(1, Batch);
}
