using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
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
/// <para>The checkpoints are opened from their folders outside the engine's model cache and placement, the towers' matrices in the
/// checkpoint's BF16 (<see cref="TowerMatrixDType"/>). The recogniser places on its device and the aligner on its own, which may be another
/// device or the CPU (sizes in <c>docs/Research/DUO_V1_WEIGHTS.md</c>). The engine never releases them, so the
/// <see cref="ObjectDisposedException"/> on engine release that <see cref="IDuoUserSpeechTranscriber"/> describes does not apply; the owner
/// disposes this transcriber.</para>
/// <para>The caller owns the devices: <c>acquireDevice</c> returns the slots taken around each decode.</para>
/// </remarks>
public sealed class Qwen3AsrDuoUserSpeechTranscriber : IDuoUserSpeechTranscriber
{
    /// <summary>The label results carry.</summary>
    public const string ModelName = "qwen3-asr-1.7b+qwen3-forced-aligner-0.6b";

    /// <summary>The dtype Duo holds the audio towers' matrices in: the released checkpoints' own, so nothing is widened to F32.</summary>
    public static DType TowerMatrixDType => DType.BF16;

    /// <summary>Recogniser tokens per second of audio the live cap allows: about 2.5 times fast speech (about 4 English words
    /// or 8 CJK characters a second, at most about 2 tokens per English word and 1 per character).</summary>
    public const int LiveTokensPerSecond = 20;

    /// <summary>Tokens the live cap adds for the <c>language X&lt;asr_text&gt;</c> prefix and the end token.</summary>
    public const int LivePrefixTokens = 16;

    private const string SourceName = "qwen3-asr";

    private readonly Qwen3AsrRecognizer _recognizer;
    private readonly IBackend _backend;
    private readonly IBackend _alignerBackend;
    private readonly Func<IDisposable>? _acquireDevice;
    private readonly Func<IBackend, IDisposable>? _acquireStage;
    private readonly CancellationToken _cancel;
    private readonly Qwen3AsrOptions _asrOptions;
    private readonly DuoUserSpeechWindow _window;
    private readonly bool _disposedInsideDeviceSlot;
    private int _disposed;

    /// <summary>Wraps <paramref name="recognizer"/>, which must have its aligner and which this transcriber then owns, running
    /// on <paramref name="backend"/>, with the aligner on <paramref name="alignerBackend"/> (null: the same backend). <paramref name="sessionCancel"/>
    /// stops a decode in progress (the step then throws <see cref="OperationCanceledException"/> and the session does not advance). With
    /// <paramref name="disposedInsideDeviceSlot"/> the owner disposes it while holding the slots <paramref name="acquireDevice"/> takes, so the release
    /// does not take them again: a slot is not re-entrant. With the aligner on another device and <paramref name="acquireStage"/> given, a decode
    /// takes each stage's device only around that stage (the backend in, its slot out) instead of both for the whole decode.</summary>
    public Qwen3AsrDuoUserSpeechTranscriber(Qwen3AsrRecognizer recognizer, IBackend backend, DuoUserSpeechOptions? options = null,
        Func<IDisposable>? acquireDevice = null, CancellationToken sessionCancel = default, bool disposedInsideDeviceSlot = false,
        IBackend? alignerBackend = null, Func<IBackend, IDisposable>? acquireStage = null)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(backend);
        if (!recognizer.HasAligner) throw new ArgumentException("Word times need the forced aligner.", nameof(recognizer));
        DuoUserSpeechOptions resolved = options ?? new DuoUserSpeechOptions();
        _window = new DuoUserSpeechWindow(resolved, Decode, trimSilence: false, isStandIn: false, SourceName, ModelName);
        _recognizer = recognizer;
        _backend = backend;
        _alignerBackend = alignerBackend ?? backend;
        _acquireDevice = acquireDevice;
        _acquireStage = _alignerBackend.Device == backend.Device ? null : acquireStage;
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
        return Open(engine.ComputeBackend, engine.ComputeBackend, recognizerDirectory, alignerDirectory, TowerMatrixDType, options, sessionCancel,
            disposedInsideDeviceSlot);
    }

    /// <summary>Loads both checkpoints, the towers' matrices in <paramref name="towerMatrixDType"/>, and opens the transcriber with the
    /// recogniser on <paramref name="backend"/> and the aligner on <paramref name="alignerBackend"/> (they may be one). A decode takes each
    /// stage's device slot around that stage; the release takes both, unless <paramref name="disposedInsideDeviceSlot"/>. A model whose backend is
    /// the CPU is held in F32, so its Linears do not widen 16-bit weights at every call.</summary>
    public static Qwen3AsrDuoUserSpeechTranscriber Open(IBackend backend, IBackend alignerBackend, string recognizerDirectory,
        string alignerDirectory, DType towerMatrixDType, DuoUserSpeechOptions? options = null, CancellationToken sessionCancel = default,
        bool disposedInsideDeviceSlot = false)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(alignerBackend);
        Qwen3AsrRecognizer recognizer = Qwen3AsrRecognizer.Open(recognizerDirectory, alignerDirectory, towerMatrixDType, backend.Device.IsCpu,
            alignerBackend.Device.IsCpu);
        try
        {
            return new Qwen3AsrDuoUserSpeechTranscriber(recognizer, backend, options, () => DeviceGate.AcquireAll([backend, alignerBackend]),
                sessionCancel, disposedInsideDeviceSlot, alignerBackend, stage => DeviceGate.Acquire(stage));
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

    /// <summary>Uploads the recogniser's weights to its device and the aligner's to its own; the caller holds the device slots.</summary>
    public void PlaceWeights()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _backend.PreloadWeights(_recognizer.RecognizerWeights());
        _alignerBackend.PreloadWeights(_recognizer.AlignerWeights());
    }

    /// <summary>Frees the recogniser's and the aligner's device copies on their backends, then releases them.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try
        {
            // The backend's device cache is not tied to the host tensors' lifetime; the split originals are freed too, in case an op promoted one.
            using (_disposedInsideDeviceSlot ? null : _acquireDevice?.Invoke())
            {
                _backend.FreeWeights(_recognizer.RecognizerWeights(includeRedundantSplits: true));
                _alignerBackend.FreeWeights(_recognizer.AlignerWeights(includeRedundantSplits: true));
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
        if (_acquireStage is not null)
        {
            // The models sit on two devices: each stage holds only its own, so the recogniser's card is free while the aligner runs.
            heard = _recognizer.Transcribe(_backend, _alignerBackend, _acquireStage, audio, _asrOptions, _cancel);
        }
        else
        {
            using (_acquireDevice?.Invoke())
            {
                heard = _recognizer.Transcribe(_backend, _alignerBackend, audio, _asrOptions, _cancel);
            }
        }
        List<WordSegment> words = new(heard.Words.Count);
        foreach (Qwen3AsrWord word in heard.Words)
        {
            words.Add(new WordSegment { Word = word.Text, Start = word.StartSeconds, End = word.EndSeconds });
        }
        return words;
    }
}
