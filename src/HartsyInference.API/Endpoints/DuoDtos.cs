using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Endpoints;

/// <summary>Body of <c>POST /v1/native/duo/sessions</c>: the Duo release, the assistant and how the conversation is rendered (see
/// <see cref="Engine.Features.DuoConversation.DuoConversationRequest"/>). Unset render settings take the release recipe's defaults.</summary>
public sealed class NativeDuoOpenRequest
{
    /// <summary>The Duo release id (<c>duo-v1-causal</c>, <c>duo-v1-2-causal</c>, <c>duo-v1-distill</c>).</summary>
    public required string Model { get; set; }

    /// <summary>The release folder (<c>realization/</c>, <c>codec/</c>, <c>intent/</c>, <c>intent_adapter/</c>). Must be an absolute path.</summary>
    public string? ModelPath { get; set; }

    /// <summary>The assistant's portrait, a base64 PNG or JPEG.</summary>
    public required string Portrait { get; set; }

    /// <summary>The assistant's description, as the Intent's system prompt takes it.</summary>
    public required string Description { get; set; }

    public int? Width { get; set; }

    public int? Height { get; set; }

    public int? Steps { get; set; }

    /// <summary>History window in frames, counting the current block (at least 34).</summary>
    public int? WindowFrames { get; set; }

    public long Seed { get; set; }

    public int? MaxNewTokens { get; set; }

    public int? MaxIntentTokens { get; set; }

    /// <summary>A GGUF block type for the Intent's decoder projections (<c>q6_k</c>, <c>q4_k</c>, ...); null keeps BF16.</summary>
    public string? IntentQuant { get; set; }

    /// <summary>The file the re-quantized Intent weights are cached in; required with <see cref="IntentQuant"/>.</summary>
    public string? IntentQuantCache { get; set; }

    /// <summary>Devices the Intent's layers are split onto after the server's own (<c>cuda:1</c>).</summary>
    public List<string>? IntentDevices { get; set; }

    /// <summary>Intent layers per device, the server's first.</summary>
    public List<int>? IntentStageLayers { get; set; }

    /// <summary>A base64 still of the user shown to the Intent as every chunk's video; null shows mid-grey.</summary>
    public string? UserImage { get; set; }

    /// <summary>The recogniser's files for spoken turns; null takes typed turns only. For <c>whisper</c>, an id found only under the models root
    /// (<c>whisper:base</c> reads <c>audio/stt/openai--whisper-base</c>) or a Whisper model folder; for <c>qwen3-asr</c>, the release's speech
    /// folder (holding <c>recognizer/</c> and <c>forced-aligner/</c>). A folder is a path under the models root, relative to it or absolute.
    /// Nothing is downloaded.</summary>
    public string? SpeechModel { get; set; }

    /// <summary>The recogniser: <c>whisper</c> (default) or <c>qwen3-asr</c>, Duo's own. Needs <see cref="SpeechModel"/>.</summary>
    public string? SpeechEngine { get; set; }

    /// <summary>Where <c>qwen3-asr</c> runs (default: the server's device): an ordinal of the server's GPU kind (<c>1</c>), <c>cuda:N</c>,
    /// <c>vulkan:N</c> or <c>cpu</c>; a second device after a comma places the forced aligner apart (<c>0,cpu</c>). Needs
    /// <see cref="SpeechModel"/>; Whisper runs on the server's device.</summary>
    public string? SpeechDevice { get; set; }

    /// <summary>A voice clip for the assistant. Duo v1 has no voice input, so a request that sets it is refused with a 400.</summary>
    public AudioClip? Voice { get; set; }
}

/// <summary>The first message on <c>GET /v1/native/duo/ws</c>: the conversation, opened as <c>POST /v1/native/duo/sessions</c> opens it (same
/// paths, limits and session cap), and how it runs live (see <see cref="Engine.Features.DuoConversation.DuoLiveOptions"/>).</summary>
public sealed class NativeDuoLiveOpenRequest
{
    /// <summary>The conversation, exactly the body of <c>POST /v1/native/duo/sessions</c>.</summary>
    public required NativeDuoOpenRequest Session { get; set; }

    /// <summary>Chunks of lead the client holds before playing, 0 to 8.</summary>
    public int LeadChunks { get; set; } = 1;

    /// <summary>Finished chunks that may wait to be paced out before the server stops generating, 1 to 16.</summary>
    public int MaxAheadChunks { get; set; } = 2;

    /// <summary><c>vad</c> (the server ends a spoken turn after <see cref="VadSilenceMs"/> of quiet) or <c>client</c> (the client sends
    /// <c>{"type":"turn_end"}</c>).</summary>
    public string? Turns { get; set; }

    public int VadSilenceMs { get; set; } = 600;

    /// <summary>PCM encoding both ways: <c>pcm16</c> (default) or <c>f32</c>, little-endian.</summary>
    public string? Format { get; set; }

    /// <summary>Microphone rate; Duo hears 16 kHz only.</summary>
    public int InputSampleRate { get; set; } = 16_000;

    /// <summary>How frames are sent: <c>png</c> (default) or <c>rgb</c> (raw RGB8 rows).</summary>
    public string? ImageFormat { get; set; }
}

/// <summary>Body of <c>POST /v1/native/duo/sessions/{id}/turns</c>: one user turn, typed (<see cref="Text"/>) or spoken (<see cref="Audio"/>, any
/// WAV the engine reads, mixed to 16 kHz mono), starting <see cref="At"/> seconds into the conversation.</summary>
public sealed class NativeDuoTurnRequest
{
    public double At { get; set; }

    public string? Text { get; set; }

    /// <summary>How long a typed turn is spoken; null spreads its words at the conversation's word pace.</summary>
    public double? Seconds { get; set; }

    public AudioClip? Audio { get; set; }
}
