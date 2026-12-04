using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Duo's own user-speech recogniser: Qwen3-ASR-1.7B for the text and Qwen3-ForcedAligner-0.6B for the word times,
/// stepped over the 0.708 s chunk clock by re-recognising the last few chunks at every step.</summary>
/// <remarks>Upstream Duo (<c>main</c>) recognises a whole recording once; the per-chunk window is this engine's live route, so
/// a word's text and times can differ from a whole-recording decode near the window's edges. <see cref="Recognizer"/> runs the
/// whole-recording call. The language is detected, as Duo does; <see cref="DuoUserSpeechOptions.Language"/> is not applied.
/// The caller owns the device: <paramref name="acquireDevice"/> returns the slot taken around each decode.</remarks>
public sealed class Qwen3AsrDuoUserSpeechTranscriber : IDuoUserSpeechTranscriber
{
    /// <summary>The label results carry.</summary>
    public const string ModelName = "qwen3-asr-1.7b+qwen3-forced-aligner-0.6b";

    private const string SourceName = "qwen3-asr";

    private readonly Qwen3AsrRecognizer _recognizer;
    private readonly IBackend _backend;
    private readonly Func<IDisposable>? _acquireDevice;
    private readonly Qwen3AsrOptions _asrOptions = new();
    private readonly DuoUserSpeechWindow _window;
    private int _disposed;

    /// <summary>Wraps <paramref name="recognizer"/>, which must have its aligner and which this transcriber then owns, running
    /// on <paramref name="backend"/>.</summary>
    public Qwen3AsrDuoUserSpeechTranscriber(Qwen3AsrRecognizer recognizer, IBackend backend, DuoUserSpeechOptions? options = null,
        Func<IDisposable>? acquireDevice = null)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(backend);
        if (!recognizer.HasAligner) throw new ArgumentException("Word times need the forced aligner.", nameof(recognizer));
        _window = new DuoUserSpeechWindow(options ?? new DuoUserSpeechOptions(), Decode, trimSilence: false, isStandIn: false,
            SourceName, ModelName);
        _recognizer = recognizer;
        _backend = backend;
        _acquireDevice = acquireDevice;
    }

    /// <summary>The recogniser, for a whole-recording transcription (Duo's offline call).</summary>
    public Qwen3AsrRecognizer Recognizer => _recognizer;

    /// <summary>The recogniser and aligner folders of a Duo release bundle: <c>speech/recognizer</c> and
    /// <c>speech/forced-aligner</c> under <paramref name="bundleRoot"/>.</summary>
    public static (string Recognizer, string Aligner) BundleFolders(string bundleRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(bundleRoot);
        return (Path.Combine(bundleRoot, "speech", "recognizer"), Path.Combine(bundleRoot, "speech", "forced-aligner"));
    }

    /// <summary>Loads both checkpoints from their folders and opens the transcriber on <paramref name="engine"/>'s compute
    /// backend, taking the device slot around each decode.</summary>
    public static Qwen3AsrDuoUserSpeechTranscriber Open(InferenceEngine engine, string recognizerDirectory, string alignerDirectory,
        DuoUserSpeechOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(engine);
        IBackend backend = engine.ComputeBackend;
        Qwen3AsrRecognizer recognizer = Qwen3AsrRecognizer.Open(recognizerDirectory, alignerDirectory);
        try
        {
            return new Qwen3AsrDuoUserSpeechTranscriber(recognizer, backend, options, () => DeviceGate.Acquire(backend));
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

    /// <summary>Frees the recogniser's device copies on the backend, then releases it.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            // The backend's device cache is not tied to the host tensors' lifetime.
            using (_acquireDevice?.Invoke())
            {
                _backend.FreeWeights(_recognizer.EnumerateWeights());
            }
            _recognizer.Dispose();
        }
    }

    private IReadOnlyList<WordSegment> Decode(float[] audio)
    {
        Qwen3AsrTranscription heard;
        using (_acquireDevice?.Invoke())
        {
            heard = _recognizer.Transcribe(_backend, audio, _asrOptions);
        }
        List<WordSegment> words = new(heard.Words.Count);
        foreach (Qwen3AsrWord word in heard.Words)
        {
            words.Add(new WordSegment { Word = word.Text, Start = word.StartSeconds, End = word.EndSeconds });
        }
        return words;
    }
}
