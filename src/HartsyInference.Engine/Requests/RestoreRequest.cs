using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Requests;

/// <summary>Video/image restoration request (SeedVR2). Exactly one of <see cref="Video"/>, <see cref="Frames"/>, or <see cref="Image"/> must be set. The target is an AREA (<see cref="TargetWidth"/>×<see cref="TargetHeight"/>) with aspect preserved — SeedVR2 has no scale factor; the bicubic area-resize is part of the model contract and the DiT restores detail at the target resolution.</summary>
public sealed record RestoreRequest
{
    /// <summary>Encoded input video (decoded via the ffmpeg subprocess decoder).</summary>
    public VideoClip? Video { get; init; }

    /// <summary>Pre-decoded RGB24 frames (used by in-process callers like the SwarmUI extension to skip the container round-trip). All frames must share one size.</summary>
    public IReadOnlyList<ImageData>? Frames { get; init; }

    /// <summary>Single still image — exercises the model's t==1 branch.</summary>
    public ImageData? Image { get; init; }

    /// <summary>Target width component of the area budget; default 1280.</summary>
    public int? TargetWidth { get; init; }

    /// <summary>Target height component of the area budget; default 720.</summary>
    public int? TargetHeight { get; init; }

    /// <summary>Frames per processing chunk; rounded up to the causal-VAE contract ((n−1) % 4 == 0).</summary>
    public int? ClipFrames { get; init; }

    /// <summary>Frames of overlap between chunks, cross-faded.</summary>
    public int? Overlap { get; init; }

    /// <summary>Wavelet transplant weight in [0,1]; 1.0 (default) = pure model output. Lower values pull the low-frequency band toward the resized input — the oversharpening guard.</summary>
    public float? Strength { get; init; }

    /// <summary>Colour transfer back to the input (ComfyUI's lab / adain modes), applied before the <see cref="Strength"/> lerp. Null keeps the model's own colours.</summary>
    public SeedVr2ColorTransfer? ColorTransfer { get; init; }

    /// <summary>Device selector the restore runs on (for example <c>cuda:1</c>), so the restore can sit on a different card from the
    /// engine's own model. Null, or the engine's own device, runs it there. The weights load on that device and stay until a
    /// restore on another device or model replaces them.</summary>
    public string? Device { get; init; }

    /// <summary>Output frame rate for encoded results; null keeps the source rate.</summary>
    public double? Fps { get; init; }

    /// <summary>RNG seed; null uses the reference default (666).</summary>
    public int? Seed { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Device and offload restrictions for this restore. Unset values inherit the engine policy.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }
}
