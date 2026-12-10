using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Stand-in for Duo's Qwen3-ASR: the engine's Whisper, held through a transcriber lease, re-decodes the last few
/// chunks at every step and times the words by cross-attention alignment. A word is committed once its end is
/// <see cref="DuoUserSpeechOptions.HoldBackSeconds"/> behind the newest audio and is never reported twice.</summary>
/// <remarks>No parity with Qwen3-ASR is claimed. Every step encodes a full 30 s Whisper window whatever the context
/// holds, so its cost is nearly constant per chunk. The caller owns the device: <paramref name="acquireDevice"/> returns the
/// slot taken around each decode, as <see cref="ITranscriberLease"/> asks of its holder.</remarks>
public sealed class WhisperDuoUserSpeechTranscriber : IDuoUserSpeechTranscriber
{
    /// <summary>The model <see cref="OpenAsync"/> loads when none is named: the smallest Whisper with a multilingual tokenizer.</summary>
    public const string DefaultModel = "whisper:base";

    private const string SourceName = "whisper-stopgap";

    private readonly ITranscriberLease _lease;
    private readonly Func<IDisposable>? _acquireDevice;
    private readonly AudioRequest _request;
    private readonly DuoUserSpeechWindow _window;
    private int _disposed;

    /// <summary>Wraps <paramref name="lease"/>, which this transcriber then owns and disposes; <paramref name="model"/> only
    /// labels results. <paramref name="acquireDevice"/> may be null for a CPU engine or a caller that holds the device.</summary>
    public WhisperDuoUserSpeechTranscriber(ITranscriberLease lease, string model, DuoUserSpeechOptions? options = null,
        Func<IDisposable>? acquireDevice = null)
    {
        ArgumentNullException.ThrowIfNull(lease);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        DuoUserSpeechOptions resolved = options ?? new DuoUserSpeechOptions();
        _window = new DuoUserSpeechWindow(resolved, Decode, trimSilence: true, isStandIn: true, SourceName, model);
        _lease = lease;
        _acquireDevice = acquireDevice;
        _request = new AudioRequest { Audio = new AudioClip { Data = [] }, Language = resolved.Language };
    }

    /// <summary>Loads <paramref name="model"/> on <paramref name="engine"/> and opens the transcriber over it; the device
    /// slot is taken around each decode, and it is not re-entrant, so a caller holding <see cref="DeviceGate"/> must release it
    /// before <see cref="Step"/>.</summary>
    public static async Task<WhisperDuoUserSpeechTranscriber> OpenAsync(InferenceEngine engine, DuoUserSpeechOptions? options = null,
        string model = DefaultModel, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ModelSpec spec = ModelResolver.Resolve(model, null, Modality.Transcribe);
        ITranscriberLease lease = await engine.Transcribe.OpenTranscriberAsync(spec, cancel).ConfigureAwait(false);
        try
        {
            return new WhisperDuoUserSpeechTranscriber(lease, model, options, () => DeviceGate.Acquire(engine.ComputeBackend));
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public DuoUserSpeechChunk Step(ReadOnlySpan<float> chunkPcm)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _window.Step(chunkPcm);
    }

    /// <inheritdoc/>
    public IReadOnlyList<DuoUserSpeechWord> Flush()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _window.Flush();
    }

    /// <inheritdoc/>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _window.Reset();
    }

    /// <inheritdoc/>
    public void PlaceWeights()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _lease.PlaceWeights();
    }

    /// <summary>Closes the lease.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _lease.Dispose();
        }
    }

    private IReadOnlyList<WordSegment> Decode(float[] audio)
    {
        using (_acquireDevice?.Invoke())
        {
            return _lease.TranscribeWords(audio, IDuoUserSpeechTranscriber.SampleRate, _request);
        }
    }
}
