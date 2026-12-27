using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.CompilerServices;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Text-to-speech service: picks a descriptor from the model spec, materializes the optional voice reference, and runs the synthesis on the shared audio device under the generation lock. A lease hands the same resident runner to a caller that gates the device itself.</summary>
public sealed partial class SpeechService : ISpeechService
{
    /// <summary>Voice references are decoded at 24 kHz — the rate the cloning models expect.</summary>
    internal const int ReferenceSampleRate = 24_000;

    private readonly InferenceEngine _engine;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal SpeechService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public void Validate(ModelSpec spec, SpeechRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Text);
        SpeechSelection selection = Select(spec, request.Voice, request.Memory, request.Text);
        RejectUnsupportedReferences(selection.Descriptor, request);
        RejectUnsupportedChunking(selection.Descriptor, request, streaming: false);
        ValidateReference(selection.Descriptor, request.Reference);
    }

    /// <inheritdoc/>
    public Task<AudioResult> SynthesizeAsync(ModelSpec spec, SpeechRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            throw new ArgumentException("No text supplied to synthesize.", nameof(request));
        }
        TtsTarget target = ResolveTarget(spec, request.Voice, request.Memory, text: request.Text);
        RejectUnsupportedReferences(target.Descriptor, request);
        RejectUnsupportedChunking(target.Descriptor, request, streaming: false);
        ValidateReference(target.Descriptor, request.Reference);
        return _engine.AudioRuntime.RunWithLoadAsync(target.Backend, Job(target), async (ct, loaded) =>
        {
            (float[]? referenceMono, string? referenceWavPath) = MaterializeReference(request.Reference);
            try
            {
                ct.ThrowIfCancellationRequested();
                ITtsRunner runner = await _engine.AudioRuntime.Tts
                    .GetOrLoadAsync(target.Key, target.LoadAsync, ct)
                    .ConfigureAwait(false);
                loaded();
                IReadOnlyList<SpeechTurn>? turns = null;
                TtsJob job = BuildJob(request.Text, request, referenceMono, referenceWavPath, ct) with { TurnSink = produced => turns = produced };
                long started = Environment.TickCount64;
                float[] samples = runner.Synthesize(target.Backend, target.Kyutai?.Bind(job) ?? job);
                if (samples is null || samples.Length == 0)
                {
                    throw new InvalidOperationException("The text-to-speech model produced no audio.");
                }
                double seconds = AudioClipCodec.Seconds(samples.Length, runner.SampleRate);
                Logs.Verbose($"[Audio][TTS] Synthesized {seconds:0.0}s @ {runner.SampleRate} Hz in {Environment.TickCount64 - started}ms.");
                return new AudioResult
                {
                    Data = AudioClipCodec.EncodeWav(samples, null, runner.SampleRate),
                    Format = "wav",
                    DurationSeconds = seconds,
                    SampleRate = runner.SampleRate,
                    Turns = turns,
                    Meta = new Dictionary<string, string>(StringComparer.Ordinal)
                    {
                        ["model"] = target.Key,
                        ["seed"] = request.Seed.ToString(CultureInfo.InvariantCulture),
                    },
                };
            }
            finally
            {
                DeleteTempReference(referenceWavPath);
            }
        }, cancel, stageBackends: target.StageBackends);
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<AudioChunk> SynthesizeStreamAsync(ModelSpec spec, SpeechRequest request, CancellationToken cancel = default) =>
        SynthesizeStreamAsync(spec, request, onTurns: null, cancel);

    /// <inheritdoc/>
    public IAsyncEnumerable<AudioChunk> SynthesizeStreamAsync(ModelSpec spec, SpeechRequest request, Action<IReadOnlyList<SpeechTurn>>? onTurns,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            throw new ArgumentException("No text supplied to synthesize.", nameof(request));
        }
        return StreamCore(ResolveTarget(spec, request.Voice, request.Memory, text: request.Text), request, onTurns, cancel);
    }

    /// <inheritdoc/>
    public async Task<ISynthesizerLease> OpenSynthesizerAsync(ModelSpec spec, CancellationToken cancel = default)
    {
        TtsTarget target = ResolveTarget(spec, voice: null, null, lease: true);
        AudioRuntime runtime = _engine.AudioRuntime;
        string? weightsVoice = target.Descriptor.VoiceSelectsWeights ? target.Variant : null;
        return await runtime.OpenLeaseAsync(target.Backend, runtime.Tts, target.Key,
            target.LoadAsync,
            runner => new SynthesizerLease(runtime, target.Key, runner, target.Backend, weightsVoice,
                target.Kyutai?.Pinned(runner, target.Backend)),
            cancel, target.StageBackends, target.EstimateWeightBytes, target.Memory, target.ReadProfile, target.Kyutai?.Window).ConfigureAwait(false);
    }

    /// <inheritdoc/>
    public async Task<IDuplexSpeechSession> OpenDuplexAsync(ModelSpec spec, DuplexSpeechRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        TtsTarget target = ResolveTarget(spec, voice: null, request.Memory, lease: true);
        if (!target.Descriptor.IsDuplex)
        {
            throw new NotSupportedException($"'{target.Key}' is a text-to-speech model with no user stream to listen to; open a full-duplex model such as 'haru'.");
        }
        float[]? reference = request.Reference is { Data.Length: > 0 } ? AudioClipCodec.DecodeMono(request.Reference, ReferenceSampleRate) : null;
        AudioRuntime runtime = _engine.AudioRuntime;
        DuplexSpeechLease lease = await runtime.OpenLeaseAsync(target.Backend, runtime.Tts, target.Key,
            target.LoadAsync,
            runner => runner is IDuplexSpeechRunner duplex
                ? new DuplexSpeechLease(runtime, target.Key, duplex.Open(request, reference), target.Backend)
                : throw new NotSupportedException($"'{target.Variant}' is a text-to-speech model with no user stream to listen to; "
                    + "open a full-duplex model such as 'haru'."),
            cancel, target.StageBackends, target.EstimateWeightBytes, target.Memory, target.ReadProfile).ConfigureAwait(false);
        return lease;
    }

    /// <inheritdoc/>
    public async Task<DuplexResult> RespondAsync(ModelSpec spec, DuplexSpeechRequest request, AudioClip user, double tailSeconds = 0,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(user);
        ArgumentNullException.ThrowIfNull(request);
        if (!(tailSeconds >= 0 && tailSeconds <= MaxTailSeconds))
        {
            throw new ArgumentOutOfRangeException(nameof(tailSeconds), tailSeconds, $"The tail is 0 to {MaxTailSeconds} seconds.");
        }
        using IDuplexSpeechSession session = await OpenDuplexAsync(spec, request, cancel).ConfigureAwait(false);
        float[] recording = AudioClipCodec.DecodeMono(user, session.SampleRate);
        return await Task.Run(() => Respond(session, recording, tailSeconds, request.MaxFrames, cancel), cancel).ConfigureAwait(false);
    }

    /// <summary>The longest silence <see cref="RespondAsync"/> appends after a recording: a minute is more than any reply needs to finish.</summary>
    public const double MaxTailSeconds = 60;

    /// <summary>Plays <paramref name="recording"/> to the session frame by frame, as in a live conversation: model frame t is heard while the
    /// user speaks frame t, so the last user frame needs no step and the reply is as long as the padded recording.</summary>
    private static DuplexResult Respond(IDuplexSpeechSession session, float[] recording, double tailSeconds, int maxFrames, CancellationToken cancel)
    {
        int frame = session.FrameSamples;
        long total = Math.Max(1L, (recording.Length + (long)frame - 1) / frame) + (long)Math.Ceiling(tailSeconds * session.SampleRate / frame);
        if (total > maxFrames || total * frame > Array.MaxLength)
        {
            throw new ArgumentException($"The recording and its tail take {total} frames, more than the {maxFrames} this conversation may run; "
                + "shorten the recording or raise MaxFrames.");
        }
        int count = (int)total;
        float[] userAudio = new float[count * frame];
        recording.CopyTo(userAudio, 0);
        float[] reply = new float[count * frame];
        System.Text.StringBuilder text = new();
        double[] seconds = new double[count];
        for (int i = 0; i < count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            DuplexFrame model = i == 0 ? session.Start() : session.Step(userAudio.AsSpan((i - 1) * frame, frame));
            if (i == 0 && count - 1 > session.RemainingFrames)
            {
                throw new ArgumentException($"The recording needs {count - 1} more frames after the prompt but the model has room for "
                    + $"{session.RemainingFrames}; shorten the recording, the reference or the card, or load the model for more positions.");
            }
            model.Audio.CopyTo(reply, i * frame);
            text.Append(model.Text);
            seconds[i] = model.ComputeSeconds;
            if (model.Done && i < count - 1)
            {
                throw new InvalidOperationException($"The conversation reached its limit after {i + 1} of {count} frames; "
                    + "shorten the recording, the reference or the card, or raise MaxFrames.");
            }
        }
        double[] steps = count > 1 ? seconds[1..] : seconds;
        Array.Sort(steps);
        return new DuplexResult(reply, userAudio, text.ToString().Trim(), session.SampleRate, count, steps[steps.Length / 2], steps[^1]);
    }

    /// <summary>Resolves the runner a request names: descriptor, load variant, backend, load context and cache key. The
    /// one formula the service calls and the leases share, so a lease and a service call on one spec meet in one cache
    /// entry.</summary>
    private TtsTarget ResolveTarget(ModelSpec spec, string? voice, MemoryPolicy? request, bool lease = false, string? text = null)
    {
        SpeechSelection selection = Select(spec, voice, request, text);
        if (lease && selection.Memory?.Retention == "unload")
            throw new NotSupportedException("A pinned audio lease cannot unload after each call. Use a single speech request or automatic retention.");
        IBackend backend = _engine.Backend;
        bool supportsShards = selection.Descriptor.SupportsLayerSharding;
        if (selection.Memory is { } memory)
        {
            MemoryDevices.ValidateBackend(backend, memory);
            AudioPlacement.ValidateDevice(memory, backend.Device.IsGpu, supportsShards && _engine.Placement.ShardDevices.Count >= 2);
        }
        TtsLoadContext context = BuildLoadContext(backend, supportsShards);
        KyutaiCall? kyutai = PlanKyutai(selection, text, voice, weightsOnly: lease);
        if (kyutai is not null) context = context with { BeforeKyutaiLoad = kyutai.BeforeLoad };
        IReadOnlyList<IBackend>? stages = context.IsSharded ? [.. context.ShardStages!.Select(s => s.Backend)] : null;
        AudioRuntime.ValidatePolicy(backend, selection.Memory, stages);
        Func<AudioLoadProfile?>? read = backend.Device.IsCpu ? selection.ReadProfile : null;
        Func<long>? estimate = context.IsSharded ? null : selection.EstimateWeightBytes;
        return new TtsTarget(selection.Descriptor, selection.Variant, backend, context, selection.Key + context.CacheSuffix(),
            stages, estimate, selection.Memory, read, kyutai);
    }

    private AudioJob Job(TtsTarget target) => new(_engine.AudioRuntime.Tts, target.Key, target.EstimateWeightBytes)
    {
        Memory = target.Memory,
        ReadProfile = target.ReadProfile,
        HostWindow = target.Kyutai?.Window,
    };

    /// <summary>Resolves the load variant for a <see cref="TtsModelDescriptor"/>: the real sub-variant the
    /// caller named -- either via <paramref name="voice"/>, or via <c>":variant"</c> in the request token,
    /// already captured in <paramref name="selector"/> -- or, for a <see cref="TtsModelDescriptor.VoiceSelectsWeights"/>
    /// descriptor with neither, the empty string signaling "no real voice; apply your own default."
    ///
    /// <para><see cref="AudioModelSelector.Parse"/> falls back to the bare catalog token (e.g. <c>"piper"</c>)
    /// for <see cref="AudioModelSelector.Variant"/> whenever the request token has no <c>':'</c> -- correct
    /// for a descriptor that treats a bare id as its own repo/model identifier (see that type's doc), but for
    /// a <c>VoiceSelectsWeights</c> descriptor that fallback is NOT a voice: Piper's catalog id is
    /// <c>"piper"</c>, and <c>"piper"</c> is not a file in <c>rhasspy/piper-voices</c>. An unparameterized
    /// request used to resolve <paramref name="selector"/>'s bare-token <c>Variant</c> straight through as if
    /// it named a real voice, and the Engine 404'd fetching <c>piper.onnx</c> instead of falling back to
    /// Piper's own documented default voice.
    ///
    /// <para>Detected by comparing <see cref="AudioModelSelector.Variant"/> to <see cref="AudioModelSelector.Id"/>
    /// rather than against the literal string <c>"piper"</c>, so the same fix covers any other
    /// <c>VoiceSelectsWeights</c> model with this shape, not just Piper. The empty-string result (not null)
    /// keeps every existing consumer of this variant -- the cache <c>key</c> above, each descriptor's own
    /// <c>LoadAsync</c> (already treating empty/<c>"default"</c> as "use my default" where that applies, e.g.
    /// Piper's), and <see cref="SynthesizerLease"/>'s voice-mismatch check -- working exactly as they did,
    /// with a type that is never actually a voice instead of one that merely looks like it could be.</para>
    ///
    /// <para><c>internal</c> so this exact decision -- not the whole <see cref="ResolveTarget"/>, which needs
    /// a live <see cref="InferenceEngine"/> for its backend/placement lookups -- has its own fast, pure unit
    /// tests.</para></summary>
    internal static string ResolveVariant(AudioModelSelector selector, TtsModelDescriptor descriptor, string? voice)
    {
        if (!descriptor.VoiceSelectsWeights)
        {
            return selector.Variant;
        }
        if (IsNamedVoice(voice))
        {
            return voice;
        }
        bool bareTokenFallback = string.Equals(selector.Variant, selector.Id, StringComparison.OrdinalIgnoreCase);
        return bareTokenFallback ? "" : selector.Variant;
    }

    /// <summary>Whether <paramref name="voice"/> names a voice rather than the model default; "default" is a placeholder
    /// some callers send.</summary>
    internal static bool IsNamedVoice([NotNullWhen(true)] string? voice) =>
        !string.IsNullOrWhiteSpace(voice) && !voice.Equals("default", StringComparison.OrdinalIgnoreCase);

    private IAsyncEnumerable<AudioChunk> StreamCore(TtsTarget target, SpeechRequest request, Action<IReadOnlyList<SpeechTurn>>? onTurns,
        CancellationToken cancel)
    {
        RejectUnsupportedReferences(target.Descriptor, request);
        RejectUnsupportedChunking(target.Descriptor, request, streaming: true);
        return _engine.AudioRuntime.RunStreamWithLoadAsync(target.Backend, Job(target),
            (ct, loaded) => StreamAttempt(target, request, onTurns, loaded, ct), cancel, target.StageBackends);
    }

    /// <summary>Materialize the reference only after admission and dispose it before any pre-output retry.</summary>
    private async IAsyncEnumerable<AudioChunk> StreamAttempt(TtsTarget target, SpeechRequest request,
        Action<IReadOnlyList<SpeechTurn>>? onTurns, Action loaded, [EnumeratorCancellation] CancellationToken cancel)
    {
        (float[]? referenceMono, string? referenceWavPath) = MaterializeReference(request.Reference);
        try
        {
            ValidateReference(target.Descriptor, referenceMono);
            TtsJob job = BuildJob(request.Text, request, referenceMono, referenceWavPath, cancel) with { TurnSink = onTurns };
            await foreach (AudioChunk chunk in StreamWork(target, job, loaded, cancel).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }
        finally
        {
            DeleteTempReference(referenceWavPath);
        }
    }

    /// <summary>Loads the runner and streams from it if it implements <see cref="IStreamingTtsRunner"/>; every other model falls back to one chunk containing the complete synthesized buffer, so <see cref="StreamCore"/> and its caller have a single code path regardless of which model is selected.</summary>
    private async IAsyncEnumerable<AudioChunk> StreamWork(TtsTarget target, TtsJob job, Action loaded, [EnumeratorCancellation] CancellationToken ct)
    {
        IBackend backend = target.Backend;
        string key = target.Key;
        ITtsRunner runner = await _engine.AudioRuntime.Tts
            .GetOrLoadAsync(key, target.LoadAsync, ct)
            .ConfigureAwait(false);
        loaded();
        long started = Environment.TickCount64;
        job = target.Kyutai?.Bind(job) ?? job;
        if (runner is IStreamingTtsRunner streaming)
        {
            await foreach (AudioChunk chunk in streaming.SynthesizeStream(backend, job, ct).ConfigureAwait(false))
            {
                yield return chunk;
            }
            Logs.Verbose($"[Audio][TTS] Streamed '{key}' in {Environment.TickCount64 - started}ms.");
        }
        else
        {
            float[] samples = runner.Synthesize(backend, job);
            if (samples is null || samples.Length == 0)
            {
                throw new InvalidOperationException("The text-to-speech model produced no audio.");
            }
            double seconds = AudioClipCodec.Seconds(samples.Length, runner.SampleRate);
            Logs.Verbose($"[Audio][TTS] Synthesized {seconds:0.0}s @ {runner.SampleRate} Hz in {Environment.TickCount64 - started}ms (single-chunk fallback, no streaming support).");
            yield return new AudioChunk(samples, runner.SampleRate, Channels: 1, StartSampleOffset: 0);
        }
    }

    /// <summary>Lets the model family reject the request's reference before its job is queued, from the WAV header alone so the
    /// samples are never allocated. A clip whose length the header cannot give is left to the checks inside the job.</summary>
    internal static void ValidateReference(TtsModelDescriptor descriptor, AudioClip? reference)
    {
        if (reference is { Data.Length: > 0 })
        {
            RejectIfNoReferences(descriptor);
        }
        if (descriptor.ValidateReferenceSeconds is null || reference is null || reference.Data.Length == 0)
        {
            return;
        }
        if (WavFile.TryReadDurationSeconds(reference.Data, out double seconds))
        {
            descriptor.ValidateReferenceSeconds(seconds);
        }
    }

    /// <summary>The same check on a reference that is already decoded, for the streaming path.</summary>
    internal static void ValidateReference(TtsModelDescriptor descriptor, float[]? referenceMono)
    {
        if (referenceMono is { Length: > 0 })
        {
            RejectIfNoReferences(descriptor);
            descriptor.ValidateReferenceSeconds?.Invoke(referenceMono.Length / (double)ReferenceSampleRate);
        }
    }

    /// <summary>Chunked long-text synthesis needs a model that declares it, and a positive chunk size. Streaming does
    /// not chunk yet, so it rejects the option rather than ignoring it.</summary>
    internal static void RejectUnsupportedChunking(TtsModelDescriptor descriptor, SpeechRequest request, bool streaming)
    {
        if (request.ChunkWords is null)
        {
            return;
        }
        if (request.ChunkWords < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(request), request.ChunkWords, "chunk_words must be at least 1.");
        }
        if (streaming)
        {
            throw new NotSupportedException("chunk_words is not supported on streaming synthesis yet; use the non-streaming request.");
        }
        if (!descriptor.SupportsChunking)
        {
            throw new NotSupportedException("chunk_words is not supported by this speech model.");
        }
    }

    /// <summary>Refuses a request that carries a voice reference (a clip or a references list) when the family takes none. It runs before
    /// any clip is decoded or written to a temp file, so the refusal does not depend on the clip's container.</summary>
    internal static void RejectUnsupportedReferences(TtsModelDescriptor descriptor, SpeechRequest request)
    {
        if (descriptor.ReferenceRejection is not { } reason)
        {
            return;
        }
        if (request.Reference is { Data.Length: > 0 } || request.References is { Count: > 0 })
        {
            throw new NotSupportedException(reason);
        }
    }

    /// <summary>Refuses a reference outright for a family that takes none. It runs before any container is parsed, so a clip the
    /// WAV header cannot measure is refused too.</summary>
    private static void RejectIfNoReferences(TtsModelDescriptor descriptor)
    {
        if (descriptor.ReferenceRejection is { } reason)
        {
            throw new NotSupportedException(reason);
        }
    }

    /// <summary>Decodes a voice reference to mono 24 kHz samples plus a temp WAV for pipelines that take a file path. Returns <c>(null, null)</c> when no reference was supplied. Shared by the batch and streaming synthesis paths and the synthesizer lease.</summary>
    internal static (float[]? Mono, string? WavPath) MaterializeReference(AudioClip? reference)
    {
        if (reference is null || reference.Data.Length == 0)
        {
            return (null, null);
        }
        float[] mono = AudioClipCodec.DecodeMono(reference, ReferenceSampleRate);
        string wavPath = Path.Combine(Path.GetTempPath(), $"hartsy_voiceref_{Guid.NewGuid():N}.wav");
        using (FileStream file = new FileStream(wavPath, FileMode.Create, FileAccess.Write))
        {
            WavFile.WriteMono16(file, mono, ReferenceSampleRate);
        }
        return (mono, wavPath);
    }

    /// <summary>Builds the per-model job for <paramref name="text"/> from the request's knobs plus the already-materialized reference. Shared by the batch and streaming synthesis paths and the synthesizer lease so their knob-mapping never drifts apart.</summary>
    internal static TtsJob BuildJob(string text, SpeechRequest request, float[]? referenceMono, string? referenceWavPath,
        CancellationToken cancel) => new TtsJob
    {
        Text = text,
        RefText = request.RefText,
        Reference = request.Reference,
        References = request.References ?? [],
        History = request.History ?? [],
        ReferenceMono24k = referenceMono,
        ReferenceWavPath = referenceWavPath,
        // "default" is a placeholder some callers send, not a real voice name.
        Voice = string.IsNullOrEmpty(request.Voice) || request.Voice.Equals("default", StringComparison.OrdinalIgnoreCase)
            ? null : request.Voice,
        Speed = request.Speed,
        Exaggeration = request.Exaggeration,
        NfeStep = request.NfeStep,
        CfgScale = request.CfgScale,
        SpeakerId = request.SpeakerId,
        NormalizeLoudness = request.NormalizeLoudness,
        Temperature = request.Temperature,
        WaveformTemperature = request.WaveformTemperature,
        TopP = request.TopP,
        TopK = request.TopK,
        MaxTokens = request.MaxTokens,
        Emotion = request.Emotion,
        EmotionReference = request.EmotionReference,
        EmotionAlpha = request.EmotionAlpha,
        EmotionText = request.EmotionText,
        EmotionFromText = request.EmotionFromText,
        SpeakingRate = request.SpeakingRate,
        PitchStd = request.PitchStd,
        Instruction = request.Instruction,
        DurationSeconds = request.DurationSeconds,
        Seed = request.Seed,
        ChunkWords = request.ChunkWords,
        Cancel = cancel,
    };

    /// <summary>Builds the load-time context: single-device (byte-identical to pre-placement behavior) unless the engine placement has ≥2 <c>ShardDevices</c>, in which case CosyVoice's Qwen2 LM gets the resolved shard backends and layer-splits across them; every other TTS family ignores the shard stages. Mirrors <c>MusicService.BuildLoadContext</c>.</summary>
    internal TtsLoadContext BuildLoadContext(IBackend primary, bool supportsLayerSharding)
    {
        IReadOnlyList<string> shardDevices = _engine.Placement.ShardDevices;
        bool sharded = supportsLayerSharding && shardDevices.Count >= 2;
        List<(string Selector, IBackend Backend)>? stages = null;
        if (sharded)
        {
            stages = new List<(string, IBackend)>(shardDevices.Count);
            foreach (string device in shardDevices)
            {
                stages.Add((device, _engine.EnsureBackend(device)));
            }
        }
        return new TtsLoadContext
        {
            Backend = primary,
            ShardStages = stages,
            ShardRatios = sharded ? _engine.Placement.ShardRatios : null,
        };
    }

    /// <summary>Deletes the temp WAV <see cref="MaterializeReference"/> wrote, logging rather than throwing on failure.</summary>
    internal static void DeleteTempReference(string? path)
    {
        if (path is null)
        {
            return;
        }
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Audio][TTS] Failed to delete the temp voice reference '{path}': {ex.Message}");
        }
    }

    /// <summary>What <see cref="ResolveTarget"/> resolved: the runner's descriptor, load variant, backend, load context,
    /// cache key, for a layer-split load the stage backends to gate, and the weight sizing for the switch check.</summary>
    private readonly record struct TtsTarget(TtsModelDescriptor Descriptor, string Variant, IBackend Backend,
        TtsLoadContext LoadContext, string Key, IReadOnlyList<IBackend>? StageBackends, Func<long>? EstimateWeightBytes,
        MemoryPolicy? Memory, Func<AudioLoadProfile?>? ReadProfile, KyutaiCall? Kyutai)
    {
        internal async Task<ITtsRunner> LoadAsync(CancellationToken cancel)
        {
            ITtsRunner runner = await Descriptor.LoadAsync(LoadContext, Variant, cancel).ConfigureAwait(false);
            return Kyutai is null ? runner : Kyutai.Window.BeforePublish(runner);
        }
    }
}
