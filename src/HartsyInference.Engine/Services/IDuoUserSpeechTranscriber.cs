namespace HartsyInference.Engine.Services;

/// <summary>Turns the user's speech into per-chunk text for Duo's conversation loop: it is stepped once per 0.708 s chunk
/// of 16 kHz mono audio, keeps the previous chunks as context, and reports the words heard with their times.</summary>
/// <remarks>Duo's own recogniser is <see cref="Qwen3AsrDuoUserSpeechTranscriber"/> (Qwen3-ASR with Qwen3-ForcedAligner);
/// <see cref="WhisperDuoUserSpeechTranscriber"/> is a stand-in on the engine's Whisper (<see cref="DuoUserSpeechChunk.IsStandIn"/>).
/// Members run on one thread at a time. When the engine
/// releases its audio models a step throws <see cref="ObjectDisposedException"/> and the transcriber is opened again.</remarks>
public interface IDuoUserSpeechTranscriber : IDisposable
{
    /// <summary>Sample rate of the audio a step takes.</summary>
    const int SampleRate = 16_000;

    /// <summary>Fewest samples in one chunk: 17 frames at 24 fps is 11,333.3 samples, so a clock that rounds down.</summary>
    const int MinChunkSamples = 11_333;

    /// <summary>Most samples in one chunk, for a clock that rounds up.</summary>
    const int MaxChunkSamples = 11_334;

    /// <summary>Appends the next chunk of the user's audio, mono in [-1, 1] at <see cref="SampleRate"/>, and returns what
    /// was heard up to its end. Chunks are consecutive: the session timeline is the running sum of their lengths.</summary>
    DuoUserSpeechChunk Step(ReadOnlySpan<float> chunkPcm);

    /// <summary>Commits every word still held back, as at the end of the user's speech, and returns them. Words come from
    /// the last step's decode; no model runs.</summary>
    IReadOnlyList<DuoUserSpeechWord> Flush();

    /// <summary>Forgets the session: the audio kept as context, the timeline and the committed words.</summary>
    void Reset();

    /// <summary>Places the recogniser's weights on its device now rather than at its first decode, so a memory plan can count them. The caller holds
    /// the device slot. The default places nothing.</summary>
    void PlaceWeights()
    {
    }
}
