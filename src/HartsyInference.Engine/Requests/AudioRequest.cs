using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>Native speech-to-text request: the audio to transcribe plus decode options. The timestamp/diarization toggles request the richer <see cref="TranscriptResult"/> outputs when the model supports them.</summary>
public sealed record AudioRequest
{
    /// <summary>Remaining host or device allocation for the active decoder pass. Set only by the service or lease.</summary>
    internal Action<long>? PendingDecodeBytes { get; init; }

    /// <summary>The audio to transcribe.</summary>
    public required AudioClip Audio { get; init; }

    /// <summary>Source language hint (ISO code, e.g. "en"); null/empty lets the model auto-detect.</summary>
    public string Language { get; init; } = "en";

    /// <summary>True to translate speech to English with multilingual Whisper. Moonshine, Moonshine Streaming, Kyutai STT and Cohere Transcribe reject translation.</summary>
    public bool Translate { get; init; }

    /// <summary>Request word-level start/end timestamps (and word segments) in the result.</summary>
    public bool WordTimestamps { get; init; }

    /// <summary>The words actually spoken, when the caller already has them (lyrics, a script). With
    /// <see cref="WordTimestamps"/> the model times this text instead of transcribing; it fits one model window (one chunk of up to 35 s for Cohere Transcribe), so a
    /// longer clip is refused. The text is assumed to be in the audio: a text that is not spoken is still laid over it. Ignored without word timestamps.</summary>
    public string? AlignText { get; init; }

    /// <summary>Request speaker diarization (who-spoke-when) in the result.</summary>
    public bool Diarization { get; init; }

    /// <summary>Optional memory and retention policy for this transcription. The request may narrow
    /// engine limits and permissions. The engine's primary device remains fixed.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }
}
