using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Duo's own user-speech recogniser: Qwen3-ASR-1.7B for the text and Qwen3-ForcedAligner-0.6B for the word times,
/// stepped over the 0.708 s chunk clock by re-recognising the last few chunks at every step.</summary>
/// <remarks>
/// <para>Upstream Duo (<c>main</c>) recognises a whole recording once; the per-chunk window is this engine's live route, so a
/// word's text and times can differ from a whole-recording decode near the window's edges. <see cref="Recognizer"/> runs the
/// whole-recording call. The language is detected, as Duo does; <see cref="DuoUserSpeechOptions.Language"/> is not applied.
/// A window detected as Japanese or Korean yields no words (the aligner cannot split them), and the session moves on.</para>
/// <para>Each step's decoding is capped by <see cref="LiveTokenLimit"/>, which also sizes the KV cache, and stops when
/// <c>sessionCancel</c> fires.</para>
/// <para>The checkpoints are opened from their folders outside the engine's model cache and placement: about 6.8 GB on the
/// device (F32 audio towers 2.5 GB, BF16 decoders 3.4 + 0.9 GB). The engine never releases them, so the
/// <see cref="ObjectDisposedException"/> on engine release that <see cref="IDuoUserSpeechTranscriber"/> describes does not
/// apply; the owner disposes this transcriber. On a 24 GB card this does not fit beside the Duo DiT at 448x640 (20.5 GB peak);
/// a conversation service sequences the two or keeps the recogniser on a second device.</para>
/// <para>The caller owns the device: <c>acquireDevice</c> returns the slot taken around each decode.</para>
/// </remarks>
public sealed class Qwen3AsrDuoUserSpeechTranscriber : IDuoUserSpeechTranscriber
{
    /// <summary>The label results carry.</summary>
    public const string ModelName = "qwen3-asr-1.7b+qwen3-forced-aligner-0.6b";

    /// <summary>Recogniser tokens per second of audio the live cap allows: about 2.5 times fast speech (about 4 English words
    /// or 8 CJK characters a second, at most about 2 tokens per English word and 1 per character).</summary>
    public const int LiveTokensPerSecond = 20;

    /// <summary>Tokens the live cap adds for the <c>language X&lt;asr_text&gt;</c> prefix and the end token.</summary>
    public const int LivePrefixTokens = 16;

    private const string SourceName = "qwen3-asr";

    private readonly Qwen3AsrRecognizer _recognizer;
    private readonly IBackend _backend;
    private readonly Func<IDisposable>? _acquireDevice;
    private readonly CancellationToken _cancel;
    private readonly Qwen3AsrOptions _asrOptions;
    private readonly DuoUserSpeechWindow _window;
    private readonly bool _disposedInsideDeviceSlot;
    private int _disposed;

    /// <summary>Wraps <paramref name="recognizer"/>, which must have its aligner and which this transcriber then owns, running
    /// on <paramref name="backend"/>. <paramref name="sessionCancel"/> stops a decode in progress (the step then throws
    /// <see cref="OperationCanceledException"/> and the session does not advance). With <paramref name="disposedInsideDeviceSlot"/> the owner
    /// disposes it while holding the slot <paramref name="acquireDevice"/> takes, so the release does not take it again: the slot is not re-entrant.</summary>
    public Qwen3AsrDuoUserSpeechTranscriber(Qwen3AsrRecognizer recognizer, IBackend backend, DuoUserSpeechOptions? options = null,
        Func<IDisposable>? acquireDevice = null, CancellationToken sessionCancel = default, bool disposedInsideDeviceSlot = false)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(backend);
        if (!recognizer.HasAligner) throw new ArgumentException("Word times need the forced aligner.", nameof(recognizer));
        DuoUserSpeechOptions resolved = options ?? new DuoUserSpeechOptions();
        _window = new DuoUserSpeechWindow(resolved, Decode, trimSilence: false, isStandIn: false, SourceName, ModelName);
        _recognizer = recognizer;
        _backend = backend;
        _acquireDevice = acquireDevice;
        _cancel = sessionCancel;
        _disposedInsideDeviceSlot = disposedInsideDeviceSlot;
        LiveTokenLimit = TokenLimit(resolved.ContextChunks);
        _asrOptions = new Qwen3AsrOptions { MaxNewTokens = LiveTokenLimit };
    }

    /// <summary>The recogniser, for a whole-recording transcription (Duo's offline call).</summary>
    public Qwen3AsrRecognizer Recognizer => _recognizer;

    /// <summary>Most tokens one step's decode writes: <see cref="TokenLimit"/> of the window.</summary>
    public int LiveTokenLimit { get; }

    /// <summary>The live cap for a window of <paramref name="contextChunks"/> 0.708 s chunks:
    /// <c>LivePrefixTokens + ceil(LiveTokensPerSecond * seconds)</c>, 130 for the default 8 chunks.</summary>
    public static int TokenLimit(int contextChunks)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(contextChunks, 1);
        double seconds = contextChunks * (double)IDuoUserSpeechTranscriber.MaxChunkSamples / IDuoUserSpeechTranscriber.SampleRate;
        return LivePrefixTokens + (int)Math.Ceiling(LiveTokensPerSecond * seconds);
    }

    /// <summary>The recogniser and aligner folders of a Duo release bundle: <c>speech/recognizer</c> and
    /// <c>speech/forced-aligner</c> under <paramref name="bundleRoot"/>.</summary>
    public static (string Recognizer, string Aligner) BundleFolders(string bundleRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(bundleRoot);
        return SpeechFolders(Path.Combine(bundleRoot, "speech"));
    }

    /// <summary>The recogniser and aligner folders of a release's speech folder: <c>recognizer</c> and <c>forced-aligner</c> under
    /// <paramref name="speechRoot"/>.</summary>
    public static (string Recognizer, string Aligner) SpeechFolders(string speechRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(speechRoot);
        return (Path.Combine(speechRoot, "recognizer"), Path.Combine(speechRoot, "forced-aligner"));
    }

    /// <summary>Loads both checkpoints from their folders and opens the transcriber on <paramref name="engine"/>'s compute
    /// backend, taking the device slot around each decode. With <paramref name="disposedInsideDeviceSlot"/> the owner disposes it while
    /// holding that slot (a conversation releases its parts inside the device slots), so the release does not take it again: the slot
    /// is not re-entrant.</summary>
    public static Qwen3AsrDuoUserSpeechTranscriber Open(InferenceEngine engine, string recognizerDirectory, string alignerDirectory,
        DuoUserSpeechOptions? options = null, CancellationToken sessionCancel = default, bool disposedInsideDeviceSlot = false)
    {
        ArgumentNullException.ThrowIfNull(engine);
        IBackend backend = engine.ComputeBackend;
        Qwen3AsrRecognizer recognizer = Qwen3AsrRecognizer.Open(recognizerDirectory, alignerDirectory);
        try
        {
            return new Qwen3AsrDuoUserSpeechTranscriber(recognizer, backend, options, () => DeviceGate.Acquire(backend), sessionCancel,
                disposedInsideDeviceSlot);
        }
        catch
        {
            recognizer.Dispose();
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

    /// <summary>Uploads both checkpoints' weights to the backend's device; the caller holds the device slot.</summary>
    public void PlaceWeights()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _backend.PreloadWeights(_recognizer.EnumerateWeights());
    }

    /// <summary>Frees the recogniser's device copies on the backend, then releases it.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try
        {
            // The backend's device cache is not tied to the host tensors' lifetime.
            using (_disposedInsideDeviceSlot ? null : _acquireDevice?.Invoke())
            {
                _backend.FreeWeights(_recognizer.EnumerateWeights());
            }
        }
        finally
        {
            _recognizer.Dispose();
        }
    }

    private IReadOnlyList<WordSegment> Decode(float[] audio)
    {
        Qwen3AsrTranscription heard;
        using (_acquireDevice?.Invoke())
        {
            heard = _recognizer.Transcribe(_backend, audio, _asrOptions, _cancel);
        }
        List<WordSegment> words = new(heard.Words.Count);
        foreach (Qwen3AsrWord word in heard.Words)
        {
            words.Add(new WordSegment { Word = word.Text, Start = word.StartSeconds, End = word.EndSeconds });
        }
        return words;
    }
}
