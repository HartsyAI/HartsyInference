using HartsyInference.Audio.Streaming;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Typed text-to-speech surface, including zero-shot voice cloning from a reference clip.</summary>
public interface ISpeechService
{
    /// <summary>Checks speech inputs and placement before model acquisition without opening a runner.</summary>
    void Validate(ModelSpec spec, SpeechRequest request) =>
        throw new NotSupportedException("This speech service does not support preflight validation.");

    /// <summary>Synthesizes speech for <paramref name="request"/>.</summary>
    Task<AudioResult> SynthesizeAsync(ModelSpec spec, SpeechRequest request, CancellationToken cancel = default);

    /// <summary>Synthesizes speech for <paramref name="request"/>, yielding audio incrementally for models that support it (currently Kyutai TTS). Models without a streaming implementation yield exactly one chunk containing the complete synthesized buffer, so callers have a single code path regardless of which model is selected.</summary>
    IAsyncEnumerable<AudioChunk> SynthesizeStreamAsync(ModelSpec spec, SpeechRequest request, CancellationToken cancel = default);

    /// <summary>Streams as <see cref="SynthesizeStreamAsync(ModelSpec, SpeechRequest, CancellationToken)"/> does, and hands the take's
    /// turns to <paramref name="onTurns"/>: the turns a one-shot synthesis returns as <see cref="AudioResult.Turns"/>, so a streamed take
    /// can be revised too. Called once, on the generating thread, before the stream ends; never for a model that returns no turns.</summary>
    IAsyncEnumerable<AudioChunk> SynthesizeStreamAsync(ModelSpec spec, SpeechRequest request, Action<IReadOnlyList<SpeechTurn>>? onTurns,
        CancellationToken cancel = default) => SynthesizeStreamAsync(spec, request, cancel);

    /// <summary>Loads the model for <paramref name="spec"/> exactly as <see cref="SynthesizeAsync"/> would (same catalog,
    /// cache key and download) and returns a lease that keeps it resident on this engine's backend until disposed; see
    /// <see cref="ISynthesizerLease"/> for the contract.</summary>
    /// <remarks>Opening runs the service path, with the engine's audio generation lock, the device gate and the
    /// memory-pressure sweep, so it waits for a generation in flight; never await it while holding
    /// <see cref="DeviceGate"/>. For a model whose voice selects its weights (Piper) the spec's variant names the
    /// voice.</remarks>
    Task<ISynthesizerLease> OpenSynthesizerAsync(ModelSpec spec, CancellationToken cancel = default) =>
        throw new NotSupportedException("This speech-service implementation does not expose synthesizer leases.");

    /// <summary>Loads a full-duplex speech-to-speech model (Haru-4B) for <paramref name="spec"/> exactly as <see cref="SynthesizeAsync"/>
    /// loads a synthesizer (same catalog, cache key and download) and opens a conversation on it; see
    /// <see cref="IDuplexSpeechSession"/>. A text-to-speech model is refused: it has no user stream to listen to.</summary>
    Task<IDuplexSpeechSession> OpenDuplexAsync(ModelSpec spec, DuplexSpeechRequest request, CancellationToken cancel = default) =>
        throw new NotSupportedException("This speech-service implementation does not expose full-duplex conversations.");

    /// <summary>Plays a recording of the user (<paramref name="user"/>, any rate, mixed to mono) to a full-duplex model frame by frame, as in
    /// a live conversation, and returns what it answered. <paramref name="tailSeconds"/> of silence (up to
    /// <see cref="SpeechService.MaxTailSeconds"/>) let the model finish after the recording ends. A recording longer than the request's
    /// <see cref="DuplexSpeechRequest.MaxFrames"/> or than the model's capacity is refused before it is played.</summary>
    Task<DuplexResult> RespondAsync(ModelSpec spec, DuplexSpeechRequest request, AudioClip user, double tailSeconds = 0, CancellationToken cancel = default) =>
        throw new NotSupportedException("This speech-service implementation does not expose full-duplex conversations.");
}
