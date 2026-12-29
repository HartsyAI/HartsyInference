using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary><see cref="ITranscriberLease"/> over a pinned <see cref="ISttRunner"/>: takes PCM straight to the runner,
/// through the same resampler <see cref="AudioClipCodec"/> uses when the rate differs, and runs it on the engine's
/// backend under the lease's call lock.</summary>
internal sealed class TranscriberLease : AudioRunnerLease, ITranscriberLease
{
    private readonly ISttRunner _runner;
    // Never stale: a backend change revokes the lease before the engine drops this backend.
    private readonly IBackend _backend;
    private readonly SttModelDescriptor _descriptor;
    private readonly Func<HostMemoryReading>? _probe;
    private readonly long _decodeBytes;

    /// <summary>Pins <paramref name="key"/> in the engine's STT cache and keeps the runner's input rate and task constraints.</summary>
    internal TranscriberLease(AudioRuntime runtime, string key, ISttRunner runner, IBackend backend, SttModelDescriptor descriptor,
        Func<HostMemoryReading>? probe = null, long decodeBytes = 0)
        : base(runtime, runtime.Stt, key)
    {
        _runner = runner;
        _backend = backend;
        _descriptor = descriptor;
        _probe = probe;
        _decodeBytes = decodeBytes;
    }

    /// <summary>Long-form decoding reuses one window at a time. Calls are serialized by BeginCall.</summary>
    private IDisposable? ReserveDecode(ref AudioRequest request)
    {
        // First installs may lack an inventory at open. CPU and CUDA can still claim the
        // actual size once the encoder and text dimensions are known.
        if (_probe is null) return null;
        if (_backend.Device.IsCuda)
        {
            WhisperDeviceWindow device = new(_backend, Closing);
            try
            {
                if (_decodeBytes > 0) device.Claim(_decodeBytes);
                request = request with { PendingDecodeBytes = device.Claim };
                return device;
            }
            catch
            {
                device.Dispose();
                throw;
            }
        }
        if (_decodeBytes == 0 && !_backend.Device.IsCpu) return null;
        AudioHostWindow window = AudioHostWindow.ForDecode(_probe, Closing);
        try
        {
            if (_decodeBytes > 0) window.Claim(_decodeBytes);
            if (_backend.Device.IsCpu) request = request with { PendingDecodeBytes = window.Claim };
            return window;
        }
        catch
        {
            window.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public void PlaceWeights()
    {
        using (BeginCall())
        {
            ThrowIfClosed();
            _backend.PreloadWeights(_runner.Weights);
        }
    }

    /// <inheritdoc/>
    public string Transcribe(ReadOnlySpan<float> pcm, int sampleRate, AudioRequest options)
    {
        ValidateCall(pcm, sampleRate, options);
        // The service takes a timed decode's text when these are set, so a plain decode here would not mean the same.
        if (options.WordTimestamps || options.Diarization)
        {
            throw new ArgumentException("A transcriber lease returns plain text; request word timestamps or diarization "
                + "through ITranscribeService.RunAsync.", nameof(options));
        }
        (float[] audio, IReadOnlyList<SpeechWindow> windows) = Prepare(pcm, sampleRate);
        string text;
        using (BeginCall())
        {
            ThrowIfClosed();
            using IDisposable? decode = ReserveDecode(ref options);
            try
            {
                text = windows.Count > 1
                    ? LongFormTranscription.Transcribe(_runner, _backend, audio, _descriptor.InputSampleRate, windows, options,
                        timed: false, Closing).Text
                    : _runner.Transcribe(_backend, audio, options);
            }
            catch (OperationCanceledException) when (Closing.IsCancellationRequested)
            {
                // A revocation that ran out of patience closed the lease mid-clip; report it as the closed lease it is.
                ThrowIfClosed();
                throw;
            }
        }
        return text?.Trim() ?? string.Empty;
    }

    /// <inheritdoc/>
    public IReadOnlyList<WordSegment> TranscribeWords(ReadOnlySpan<float> pcm, int sampleRate, AudioRequest options)
    {
        ValidateCall(pcm, sampleRate, options);
        if (options.Diarization)
        {
            throw new ArgumentException("A transcriber lease does not diarize; request it through "
                + "ITranscribeService.RunAsync.", nameof(options));
        }
        AudioRequest timed = options with { WordTimestamps = true };
        (float[] audio, IReadOnlyList<SpeechWindow> windows) = Prepare(pcm, sampleRate);
        IReadOnlyList<SttSegment>? segments;
        using (BeginCall())
        {
            ThrowIfClosed();
            using IDisposable? decode = ReserveDecode(ref timed);
            try
            {
                segments = windows.Count > 1
                    ? LongFormTranscription.Transcribe(_runner, _backend, audio, _descriptor.InputSampleRate, windows, timed,
                        timed: true, Closing).Segments
                    : _runner.TranscribeTimedWithText(_backend, audio, timed, Closing)?.Segments;
            }
            catch (OperationCanceledException) when (Closing.IsCancellationRequested)
            {
                ThrowIfClosed();
                throw;
            }
        }
        if (segments is null)
        {
            throw new NotSupportedException($"'{ModelKey}' emits no timestamp tokens, so it cannot time words; "
                + "only the Whisper family and Cohere Transcribe can.");
        }
        List<WordSegment> words = new List<WordSegment>(segments.Count);
        foreach (SttSegment segment in segments)
        {
            if (segment.IsWord)
            {
                words.Add(new WordSegment { Word = segment.Text.Trim(), Start = segment.Start, End = segment.End });
            }
        }
        return words;
    }

    private void ValidateCall(ReadOnlySpan<float> pcm, int sampleRate, AudioRequest options)
    {
        ThrowIfClosed();
        ArgumentNullException.ThrowIfNull(options);
        _descriptor.ValidateTask(options, nameof(options));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (pcm.IsEmpty)
        {
            throw new ArgumentException("No audio supplied to transcribe.", nameof(pcm));
        }
        if (options.Memory is not null)
        {
            throw new ArgumentException("A transcriber lease has already pinned its model. Use ITranscribeService.RunAsync "
                + "to apply a memory policy per request.", nameof(options));
        }
    }

    /// <summary>Checks the clip against the length limit and returns it at the runner's rate, planned into its windows.</summary>
    private (float[] Audio, IReadOnlyList<SpeechWindow> Windows) Prepare(ReadOnlySpan<float> pcm, int sampleRate)
    {
        LongFormTranscription.RequireWithinLimit(_runner.MaxInputSeconds, pcm.Length / (double)sampleRate, nameof(pcm));
        float[] audio = sampleRate == _descriptor.InputSampleRate ? pcm.ToArray()
            : Resampler.Create(sampleRate, _descriptor.InputSampleRate).Resample(pcm);
        return (audio, LongFormTranscription.Plan(audio, _descriptor.InputSampleRate, _runner));
    }
}
