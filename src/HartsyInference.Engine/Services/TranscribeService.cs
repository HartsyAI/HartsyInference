using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Speech-to-text service: decodes the clip to the descriptor's input rate and runs the transcription on the
/// shared audio device under the generation lock; a lease hands the same resident runner to a caller that passes PCM
/// and gates the device itself. Whisper times words by cross-attention alignment (see <see cref="BuildWords"/>) and
/// diarization comes from <see cref="SpeakerDiarizer"/>.</summary>
public sealed class TranscribeService : ITranscribeService
{
    private readonly InferenceEngine _engine;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal TranscribeService(InferenceEngine engine) => _engine = engine;

    /// <summary>Check the selected device before a denied request can initialize the lazy backend.
    /// Score release and runner callbacks see the same constraints as admission.</summary>
    private AudioRequest ResolveMemory(AudioRequest request) =>
        request.Memory is null && _engine.MemoryPolicy is null ? request
            : request with { Memory = _engine.ResolvePrimaryMemory(request.Memory) };

    /// <summary>The batch Whisper inventory does not include a CAM++ pass. SheetSage2 loads
    /// its own music checkpoint and score state, outside the speech runner's weight estimate.</summary>
    internal static string? MissingProfile(bool gpu, MemoryPolicy? memory, bool diarization, bool writesScore)
    {
        if (!gpu || memory?.ConstrainsVram != true) return null;
        if (writesScore)
            return "SheetSage2 has no verified score transcription memory profile. Cannot verify the requested VRAM limit or reserve.";
        return diarization ? "Diarization adds an unprofiled CAM++ speaker encoder. Cannot verify the requested VRAM limit or reserve." : null;
    }

    /// <inheritdoc/>
    public Task<TranscriptResult> RunAsync(ModelSpec spec, AudioRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        request = ResolveMemory(request);
        (SttModelDescriptor descriptor, string repo) = ResolveTarget(spec);
        descriptor.ValidateTask(request, nameof(request));
        IBackend backend = _engine.Backend;
        if (MissingProfile(backend.Device.IsGpu, request.Memory, request.Diarization, descriptor.WritesScore) is string reason)
            throw new NotSupportedException(reason);

        AudioJob job = BatchJob(spec, repo, backend.Device.IsCpu) with { Memory = request.Memory };
        if (job.HostWindow is { } window)
            request = request with { PendingDecodeBytes = window.Claim };
        else if (backend.Device.IsCuda && job.ReadProfile is not null)
        {
            WhisperDeviceWindow device = new(backend, cancel);
            job = job with { DecodeWindow = device };
            request = request with { PendingDecodeBytes = device.Claim };
        }
        return _engine.AudioRuntime.RunWithLoadAsync(backend, job, async (ct, weightsLoaded) =>
        {
            // Decode straight to the rate the pipeline wants (it would resample otherwise).
            float[] audio = AudioClipCodec.DecodeMono(request.Audio, descriptor.InputSampleRate);
            if (audio.Length == 0)
            {
                throw new ArgumentException("The audio to transcribe decoded to no samples.", nameof(request));
            }
            ct.ThrowIfCancellationRequested();

            ISttRunner runner = await _engine.AudioRuntime.Stt
                .GetOrLoadAsync(repo, token => descriptor.LoadAsync(repo, token), ct).ConfigureAwait(false);
            weightsLoaded();
            double seconds = AudioClipCodec.Seconds(audio.Length, descriptor.InputSampleRate);
            LongFormTranscription.RequireWithinLimit(runner.MaxInputSeconds, seconds, nameof(request));
            IReadOnlyList<SpeechWindow> windows = LongFormTranscription.Plan(audio, descriptor.InputSampleRate, runner);
            long started = Environment.TickCount64;
            bool timed = request.WordTimestamps || request.Diarization;
            if (request.WordTimestamps && !string.IsNullOrWhiteSpace(request.AlignText) && windows.Count > 1)
            {
                throw new ArgumentException(
                    $"Known text is aligned within one {runner.MaxInputSeconds:0}-second window, but the clip needs {windows.Count}.",
                    nameof(request));
            }

            IReadOnlyList<SttSegment>? segments = null;
            string text;
            if (windows.Count > 1)
            {
                LongFormTranscript longForm = LongFormTranscription.Transcribe(runner, backend, audio,
                    descriptor.InputSampleRate, windows, request, timed, ct);
                text = longForm.Text;
                segments = longForm.Segments;
                if (timed)
                {
                    WarnIfUntimed(repo, segments, request);
                }
            }
            else
            {
                string? timedText = null;
                if (timed)
                {
                    (string? Text, IReadOnlyList<SttSegment> Segments)? decoded = runner.TranscribeTimedWithText(backend, audio, request, ct);
                    segments = decoded?.Segments;
                    timedText = decoded?.Text;
                    WarnIfUntimed(repo, segments, request);
                }
                ct.ThrowIfCancellationRequested();

                // A timestamped decode already produced the text (the model's own, which the spans may not spell back); re-running the plain decode would double the cost.
                // The model's own text is used as it is, silence (empty) included: a decode that returned a result is not decoded again.
                text = timedText
                    ?? (segments is { Count: > 0 } ? SttSegment.Join(segments) : runner.Transcribe(backend, audio, request, ct));
            }
            ct.ThrowIfCancellationRequested();
            Logs.Verbose($"[Audio][STT] Transcribed {seconds:0.0}s in {windows.Count} window(s) "
                + $"via {repo} in {Environment.TickCount64 - started}ms.");

            IReadOnlyList<DiarizedSegment>? speakers = null;
            if (request.Diarization)
            {
                // CAM++ is a 16 kHz model, so the clip is re-decoded rather than resampled from the STT rate.
                float[] mono16k = descriptor.InputSampleRate == SpeakerDiarizer.SampleRate ? audio
                    : AudioClipCodec.DecodeMono(request.Audio, SpeakerDiarizer.SampleRate);
                speakers = SpeakerDiarizer.Shared().Diarize(backend, mono16k, segments, ct);
            }

            return new TranscriptResult
            {
                Text = text?.Trim() ?? string.Empty,
                Language = request.Language,
                Words = request.WordTimestamps ? BuildWords(segments, speakers) : null,
                Speakers = speakers,
                Duration = seconds,
                WindowCount = windows.Count,
            };
        }, cancel);
    }

    /// <inheritdoc/>
    public Task<ScoreTranscriptResult> RunScoreAsync(ModelSpec spec, AudioRequest request, CancellationToken cancel = default)
        => RunScoreAsync(spec, request, default, cancel);

    /// <summary>What a caller inside the engine adds to a score transcription: where its progress goes, and whether the model leaves the device when the job ends.</summary>
    /// <param name="Progress">Receives (ticks done, ticks in all) as the transcription runs.</param>
    /// <param name="ReleaseAfter">Drops the transcriber and its device memory at the end of the job, whether it ended well, failed or was cancelled. For a step that loads another model next.</param>
    internal readonly record struct ScoreRun(Action<int, int>? Progress = null, bool ReleaseAfter = false);

    /// <summary>Refuses a backend the transcriber of <paramref name="spec"/> cannot run on, with the model's own message, before anything is fetched or loaded.</summary>
    internal void RequireBackend(ModelSpec spec)
    {
        (SttModelDescriptor descriptor, _) = ResolveTarget(spec);
        descriptor.RequireBackend?.Invoke(_engine.Backend);
    }

    /// <inheritdoc/>
    public bool WritesScore(ModelSpec spec) => ResolveTarget(spec).Descriptor.WritesScore;

    /// <summary>The score transcription of <see cref="RunScoreAsync(ModelSpec, AudioRequest, CancellationToken)"/> with its progress and its release.</summary>
    internal Task<ScoreTranscriptResult> RunScoreAsync(ModelSpec spec, AudioRequest request, ScoreRun run, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(request);
        request = ResolveMemory(request);
        (SttModelDescriptor descriptor, string repo) = ResolveTarget(spec);
        IBackend backend = _engine.Backend;
        // Both refusals come before the model is fetched: a speech model cannot write a score, and the score model needs a device the host may not have.
        if (!descriptor.WritesScore)
        {
            throw new NotSupportedException($"'{repo}' transcribes speech, not music, so it cannot write a score. Use '{MusicScoreSteps.TranscriberId}'.");
        }
        descriptor.RequireBackend?.Invoke(backend);
        if (MissingProfile(backend.Device.IsGpu, request.Memory, request.Diarization, descriptor.WritesScore) is string reason)
            throw new NotSupportedException(reason);

        return _engine.AudioRuntime.RunAsync(backend, Job(repo) with { Memory = request.Memory }, async ct =>
        {
            try
            {
                float[] audio = AudioClipCodec.DecodeMono(request.Audio, descriptor.InputSampleRate);
                if (audio.Length == 0)
                {
                    throw new ArgumentException("The audio to transcribe decoded to no samples.", nameof(request));
                }
                ct.ThrowIfCancellationRequested();

                ISttRunner runner = await _engine.AudioRuntime.Stt
                    .GetOrLoadAsync(repo, token => descriptor.LoadAsync(repo, token), ct).ConfigureAwait(false);
                long started = Environment.TickCount64;
                ScoreTranscriptResult result = runner.TranscribeScore(backend, audio, request, ct, run.Progress)
                    ?? throw new NotSupportedException(
                        $"'{repo}' transcribes speech, not music, so it cannot write a score. Use 'sheetsage2'.");
                Logs.Verbose($"[Audio][STT] Scored {AudioClipCodec.Seconds(audio.Length, descriptor.InputSampleRate):0.0}s "
                    + $"via {repo} in {Environment.TickCount64 - started}ms ({result.WindowCount} window(s)).");
                return result;
            }
            finally
            {
                if (run.ReleaseAfter && request.Memory?.Retention != "keep")
                {
                    _engine.AudioRuntime.Release(_engine.AudioRuntime.Stt, repo, backend, runner => runner.Weights);
                }
            }
        }, cancel);
    }

    /// <inheritdoc/>
    public async Task<ITranscriberLease> OpenTranscriberAsync(ModelSpec spec, CancellationToken cancel = default)
    {
        (SttModelDescriptor descriptor, string repo) = ResolveTarget(spec);
        return await OpenRunnerAsync(BatchJob(spec, repo), descriptor,
            token => descriptor.LoadAsync(repo, token), cancel).ConfigureAwait(false);
    }

    /// <summary>Opens a lease on the Whisper checkpoint in <paramref name="folder"/>, read from disk only (nothing is fetched, optional
    /// files included). It shares the STT cache under <paramref name="key"/>: a repo id when the folder is that repo's place under the
    /// models root, so a runner the service already loaded for it is reused, else the folder's full path.</summary>
    internal async Task<ITranscriberLease> OpenWhisperFolderAsync(string folder, string key, string? modelName, CancellationToken cancel = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        ArgumentException.ThrowIfNullOrWhiteSpace(key);
        AudioJob job = new(_engine.AudioRuntime.Stt, key, () => AudioWeightFootprint.Estimate(Path.GetFullPath(folder), "stt"))
        {
            ReadProfile = () => WhisperWeightInventory.TryReadFolder(folder, modelName, out WhisperWeightInventory? weights, out _)
                ? WhisperProfile(weights) : null,
        };
        return await OpenRunnerAsync(job, SttCatalog.Whisper,
            token => Task.Run(() => SttCatalog.WhisperRunner(WhisperPipeline.LoadFromDirectory(folder, modelName)), token),
            cancel).ConfigureAwait(false);
    }

    /// <summary>Publish the full runner inventory even when a lease opens it first. Pinning allocates
    /// the weights only. A later batch request or lease call must reacquire its own decoder window.</summary>
    internal async Task<ITranscriberLease> OpenRunnerAsync(AudioJob job, SttModelDescriptor descriptor,
        Func<CancellationToken, Task<ISttRunner>> load, CancellationToken cancel)
    {
        IBackend backend = _engine.Backend;
        AudioRuntime runtime = _engine.AudioRuntime;
        Func<HostMemoryReading> probe = _engine.HostMemoryProbe;
        AudioHostWindow? window = job.ReadProfile is null ? null
            : new AudioHostWindow(probe, static weights => weights with { DecodeCacheBytes = 0 }, supportsGpu: true);
        return await runtime.OpenLeaseAsync(backend, runtime.Stt, job.Key, load,
            runner => new TranscriberLease(runtime, job.Key, runner, backend, descriptor, window is null ? null : probe,
                window?.Weights?.DecodeCacheBytes ?? 0), cancel, estimateWeightBytes: job.EstimateWeightBytes,
            memory: job.Memory, readProfile: job.ReadProfile, hostWindow: window).ConfigureAwait(false);
    }

    /// <summary>Warns that word timestamps were asked for but <paramref name="segments"/> carries none: null when the model
    /// emits no timestamp tokens, empty when no well-formed pair came back.</summary>
    private static void WarnIfUntimed(string repo, IReadOnlyList<SttSegment>? segments, AudioRequest request)
    {
        if (!request.WordTimestamps)
        {
            return;
        }
        if (segments is null)
        {
            Logs.Warning($"[Audio][STT] '{repo}' emits no timestamp tokens — returning Words = null. "
                + "Only the Whisper family (whisper / distilwhisper / whisperstreaming) and Cohere Transcribe can time a transcript.");
        }
        else if (segments.Count == 0)
        {
            Logs.Warning($"[Audio][STT] '{repo}' produced no timed span (no speech, or no well-formed timestamp pair) — returning Words = null.");
        }
    }

    /// <summary>The service and preview resolve the same local inventory without invoking a download.</summary>
    internal AudioJob BatchJob(ModelSpec spec, string repo, bool cpu = false)
    {
        AudioJob ordinary = Job(repo);
        if (!SttCatalog.IsWhisperFamily(AudioModelSelector.Parse(spec).Id)) return ordinary;
        return ordinary with
        {
            HostWindow = cpu ? new AudioHostWindow(_engine.HostMemoryProbe, static weights => weights) : null,
            ReadProfile = () => WhisperWeightInventory.TryRead(repo, out WhisperWeightInventory? weights, out _)
                ? WhisperProfile(weights) : null,
        };
    }

    private static AudioLoadProfile WhisperProfile(WhisperWeightInventory weights) =>
        new(weights.MappedBytes, weights.MaterializedBytes, weights.DeviceWeightBytes, weights.DecodeCacheBytes);

    /// <summary>The runtime job for <paramref name="repo"/>'s runner.</summary>
    private AudioJob Job(string repo) => new(_engine.AudioRuntime.Stt, repo, EstimateWeightBytes(repo));

    /// <summary>Sizes <paramref name="repo"/>'s downloaded weights for the switch check.</summary>
    private static Func<long> EstimateWeightBytes(string repo) => () => AudioWeightFootprint.Estimate(repo, "stt");

    /// <summary>The descriptor and resolved repo (the cache key) a spec names; the one resolution the service calls and
    /// the lease share.</summary>
    internal static (SttModelDescriptor Descriptor, string Repo) ResolveTarget(ModelSpec spec)
    {
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        SttModelDescriptor descriptor = SttCatalog.Resolve(selector.Id);
        return (descriptor, descriptor.ResolveRepo(selector.Variant));
    }

    /// <summary>Projects the model's timed spans onto <see cref="WordSegment"/>s. A Whisper-family model returns true
    /// words; a model with only phrase timestamps would carry the whole span's text in
    /// <see cref="WordSegment.Word"/>. Speaker indices are filled from the diarized span with the largest time
    /// overlap.</summary>
    private static IReadOnlyList<WordSegment>? BuildWords(IReadOnlyList<SttSegment>? segments,
        IReadOnlyList<DiarizedSegment>? speakers)
    {
        if (segments is not { Count: > 0 })
        {
            return null;
        }
        List<WordSegment> words = new List<WordSegment>(segments.Count);
        foreach (SttSegment segment in segments)
        {
            words.Add(new WordSegment
            {
                Word = segment.Text.Trim(),
                Start = segment.Start,
                End = segment.End,
                Speaker = SpeakerFor(segment, speakers),
            });
        }
        return words;
    }

    /// <summary>The diarized speaker whose span overlaps <paramref name="segment"/> most, or null when none does.</summary>
    private static int? SpeakerFor(SttSegment segment, IReadOnlyList<DiarizedSegment>? speakers)
    {
        if (speakers is not { Count: > 0 })
        {
            return null;
        }
        int? best = null;
        double bestOverlap = 0d;
        foreach (DiarizedSegment span in speakers)
        {
            double overlap = Math.Min(segment.End, span.End) - Math.Max(segment.Start, span.Start);
            if (overlap > bestOverlap)
            {
                bestOverlap = overlap;
                best = span.Speaker;
            }
        }
        return best;
    }
}
