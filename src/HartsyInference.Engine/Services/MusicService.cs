using System.Globalization;
using HartsyInference.Audio.Dsp.Cleanup;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>Text-to-music service: picks a descriptor from the model spec and runs the generation on the shared audio device under the generation lock. Covers MusicGen, AudioGen, ACE-Step, YuE, and HeartMuLa.</summary>
public sealed partial class MusicService : IMusicService
{
    /// <summary>The result note naming the settings the family did not read.</summary>
    internal const string IgnoredInputsKey = "ignoredInputs";

    /// <summary>The result note listing the problems and warnings of a score given to the request.</summary>
    internal const string ScoreWarningsKey = "scoreWarnings";

    /// <summary>The result note naming a non-default WAV sample format.</summary>
    internal const string WavFormatKey = "wavFormat";

    /// <summary>Share of a cold run's progress given to loading; an estimate.</summary>
    private const double LoadingShare = 0.10;

    private const string LogTag = "[Audio][Music]";

    private readonly InferenceEngine _engine;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal MusicService(InferenceEngine engine) => _engine = engine;

    /// <summary>Replaces how a music runner is loaded, for a test that must see when a load happens and what is resident then; null loads through the family's descriptor.</summary>
    internal Func<MusicModelDescriptor, MusicLoadContext, AudioModelSelector, CancellationToken, Task<IMusicRunner>>? RunnerLoader { get; set; }

    private Task<IMusicRunner> LoadRunner(MusicModelDescriptor descriptor, MusicLoadContext loadContext, AudioModelSelector selector, CancellationToken token)
        => RunnerLoader is { } loader ? loader(descriptor, loadContext, selector, token) : descriptor.LoadAsync(loadContext, selector, token);

    /// <summary>ACE-Step puts the style in genre and the lyrics in prompt, so either alone is enough. ControlFoley also scores a video
    /// or follows a reference clip with neither; no other model reads those inputs that way.</summary>
    internal static bool HasPromptOrConditioning(ModelSpec spec, MusicRequest request)
    {
        if (!string.IsNullOrWhiteSpace(request.Prompt) || !string.IsNullOrWhiteSpace(request.Genre))
        {
            return true;
        }

        bool controlFoley = string.Equals(AudioModelSelector.Parse(spec).Id, "controlfoley", StringComparison.OrdinalIgnoreCase);
        return controlFoley && (request.Video is { Data.Length: > 0 } || request.ReferenceAudio is { Data.Length: > 0 });
    }

    /// <inheritdoc/>
    public Task<AudioResult> GenerateAsync(ModelSpec spec, MusicRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        CheckedRequest checkedRequest = Check(spec, request, scoreWhat: null);
        AudioModelSelector selector = checkedRequest.Selector;
        IReadOnlyList<string> ignored = checkedRequest.Ignored;
        IReadOnlyList<string> scoreWarnings = checkedRequest.ScoreWarnings;
        request = checkedRequest.Request;
        LogIgnored(selector.Id, ignored);
        LogScoreWarnings(selector.Id, scoreWarnings);
        if (checkedRequest.Steps.Any)
        {
            return GenerateWithScoreAsync(spec, checkedRequest, progress, cancel);
        }
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        ThrottledProgress throttle = new ThrottledProgress(progress ?? new LoggedProgress(LogTag));
        WavSampleFormat wavFormat = request.WavFormat ?? WavSampleFormat.Pcm16;
        IBackend backend = _engine.Backend;
        MusicLoadContext loadContext = BuildLoadContext(backend, request, descriptor.SupportsLayerSharding);
        string checkpointKey = descriptor.CacheKey(selector);
        string key = checkpointKey + loadContext.CacheSuffix();
        IReadOnlyDictionary<string, string>? plainNotes = PlainNotes(request);

        bool musicGen = backend.Device.IsCpu && descriptor == MusicCatalog.MusicGen && checkpointKey == MusicGenHostProfile.Small;
        AudioJob job = Job(key, checkpointKey, loadContext, request, FootprintOf(descriptor, request));
        return _engine.AudioRuntime.RunWithLoadAsync(backend, job, (ct, _) => FlushOnFailure(throttle, async () =>
        {
            bool resident = _engine.AudioRuntime.Music.IsResident(key);
            StagedProgress staged = new StagedProgress(RunStages(descriptor, request, resident), throttle);
            if (!resident)
                staged.Report(MusicStageNames.Loading, 0, 1);
            using MusicGenRun? admission = musicGen && !resident ? new MusicGenRun(_engine, request, ct) : null;
            MusicLoadContext context = admission is null ? loadContext : loadContext with { BeforeMusicGenLoad = admission.BeforeLoad };
            Task<IMusicRunner> Load(CancellationToken token)
            {
                Task<IMusicRunner> loading = LoadRunner(descriptor, context, selector, token);
                return admission is null ? loading : admission.BeforePublishAsync(loading);
            }
            IMusicRunner runner = await _engine.AudioRuntime.Music.GetOrLoadAsync(key, Load, ct).ConfigureAwait(false);
            ct.ThrowIfCancellationRequested();
            MusicRequest run = await WithDecoderAsync(descriptor, checkedRequest.DecoderName, request, ct).ConfigureAwait(false);
            return Render(runner, backend, run, staged, ct, key, wavFormat, ignored, scoreWarnings, plainNotes, descriptor.StageSchema);
        }), cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null,
            reserveResident: musicGen ? ct => ReserveResidentMusicGen(key, request, ct) : null);
    }

    /// <summary>Synthesizes <paramref name="request"/> on the loaded runner and wraps the audio as the result: the one render every music run ends in, with or without the score steps.</summary>
    private static AudioResult Render(IMusicRunner runner, IBackend backend, MusicRequest request, StagedProgress staged, CancellationToken ct, string key,
        WavSampleFormat wavFormat, IReadOnlyList<string> ignored, IReadOnlyList<string> scoreWarnings, IReadOnlyDictionary<string, string>? stepNotes,
        StageSchema? stageSchema = null)
    {
        long started = Environment.TickCount64;
        MusicAudio audio = runner.Synthesize(backend, request, staged, ct);
        if (audio.Left is null || audio.Left.Length == 0)
        {
            throw new InvalidOperationException("The music model produced no audio.");
        }
        double seconds = AudioClipCodec.Seconds(audio.Left.Length, runner.SampleRate);
        Logs.Verbose($"[Audio][Music] Generated {seconds:0.0}s @ {runner.SampleRate} Hz "
            + $"({(audio.Right is null ? "mono" : "stereo")}) in {Environment.TickCount64 - started}ms.");
        byte[] wav = AudioClipCodec.EncodeWav(audio.Left, audio.Right, runner.SampleRate, wavFormat);
        staged.Complete();
        AudioResult result = new AudioResult
        {
            Data = wav,
            Format = "wav",
            DurationSeconds = seconds,
            SampleRate = runner.SampleRate,
            Meta = BuildMeta(key, request.Seed ?? 0, audio, ignored, wavFormat, scoreWarnings, stepNotes),
        };
        return WithStages(result, stageSchema, runner, request, audio);
    }

    /// <inheritdoc/>
    public void Validate(ModelSpec spec, MusicRequest request, bool scoreOnly = false)
    {
        CheckedRequest checkedRequest = Check(spec, request, scoreOnly ? "plan a score" : null);
        // The one check that needs the device: a cover is transcribed on the GPU, so the CPU is refused before anything is fetched.
        if (checkedRequest.Steps.Transcribe)
        {
            _engine.TranscribeInternal.RequireBackend(MusicScoreSteps.TranscriberSpec);
        }
    }

    /// <inheritdoc/>
    public void CheckCheckpoint(ModelSpec spec, MusicRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Loras is not { Entries.Count: > 0 })
            return;
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        IMusicRecipe recipe = ResolveRecipe(selector);
        // A family that does not read LoRAs refuses them by name at its own check, so its checkpoint is not read here.
        if (recipe.ConstraintsFor(VariantOf(selector, recipe)).Inputs is not { } inputs || !inputs.HasFlag(MusicInputs.Loras))
            return;
        string? path = selector.LocalPath;
        if (path is not { Length: > 0 } || !File.Exists(path))
            return;
        _ = CheckpointHeader.Read(path);
    }

    /// <summary>What the request check settled: the family, the request with the recipe's defaults applied, and the inputs it does not read.</summary>
    private readonly record struct CheckedRequest(AudioModelSelector Selector, MusicRequest Request, IReadOnlyList<string> Ignored,
        IReadOnlyList<string> ScoreWarnings, ScoreSteps Steps, StageResume? Resume = null, string? DecoderName = null);

    /// <summary>The one request check behind <see cref="Validate"/>, <see cref="GenerateAsync"/>, <see cref="PlanScoreAsync"/> and <see cref="BudgetAsync"/>: it resolves the
    /// family, its limits and inputs, and the defaults, and opens no backend, loads nothing and logs nothing. <paramref name="scoreWhat"/> is set for a score pass, which a family with no score planning refuses.</summary>
    private CheckedRequest Check(ModelSpec spec, MusicRequest request, string? scoreWhat)
    {
        ArgumentNullException.ThrowIfNull(request);
        // An instrumental song needs no lyrics, and a style is optional too: the steps have words of their own for both.
        if (scoreWhat is null && request.ResumeFrom is null && !request.Instrumental && !HasPromptOrConditioning(spec, request))
        {
            throw new ArgumentException("No prompt, genre, video or reference audio supplied to generate music.", nameof(request));
        }
        RequireKnownWavFormat(request);
        // SwarmUI's prompt-parser resolves <weight[N]:text>/<alternate:...>/<fromto[N]:...> as literal tags in the final prompt text;
        // no music model reads a per-token weight, so this is a tag-leak cleanup, the request's one normalization point.
        request = request with
        {
            Prompt = PromptTagFlattening.Flatten(request.Prompt, weightsAsParens: false),
            Genre = PromptTagFlattening.Flatten(request.Genre, weightsAsParens: false),
            LmNegativePrompt = PromptTagFlattening.Flatten(request.LmNegativePrompt, weightsAsParens: false),
        };
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        IMusicRecipe recipe = ResolveRecipe(selector);
        string variant = VariantOf(selector, recipe);
        MusicConstraints constraints = recipe.ConstraintsFor(variant);
        if (scoreWhat is not null)
        {
            MusicRequestValidator.RequireScorePlanning(selector.Id, constraints, scoreWhat);
        }
        ValidateEditingModes(request);
        IReadOnlyList<string> ignored = MusicRequestValidator.CheckInputs(selector.Id, constraints, request);
        request = ResolveMemory(selector, request);
        (StageResume? resume, string? decoderName) = CheckStages(spec, selector, constraints, scoreWhat, ref request, ref ignored);
        ScoreSteps steps = resume is null ? MusicScoreSteps.Decide(constraints, request) : ScoreSteps.None;
        if (steps.Instrumental && !steps.Transcribe && !steps.PlansFirst)
        {
            // A score the caller wrote that cannot be made instrumental is refused here, with everything else, before anything is fetched.
            MusicScoreSteps.Instrumentalize(request, MusicScoreSteps.ScoreOrigin.Given, keepChords: true, callerMode: MusicScoreSteps.CallerMode(request));
        }
        request = WithRecipeDefaults(selector, recipe, variant, constraints, request);
        return new CheckedRequest(selector, request, ignored, ScoreProblems(constraints, request), steps, resume, decoderName);
    }

    /// <summary>The problems and warnings of a score the request brings, for a family that takes one. The score is still used exactly as written;
    /// this only reports. A request that turns the planning off ignores its score, so nothing is reported for it.</summary>
    internal static IReadOnlyList<string> ScoreProblems(MusicConstraints constraints, MusicRequest request)
    {
        if (constraints.Inputs is not MusicInputs read || !read.HasFlag(MusicInputs.ScorePlanning)
            || string.IsNullOrWhiteSpace(request.Yue2Abc) || string.Equals(request.Yue2Cot?.Trim(), "off", StringComparison.OrdinalIgnoreCase))
        {
            return [];
        }
        return ScoreService.Describe(request.Yue2Abc);
    }

    /// <summary>The variant the request runs under, resolved once for the limits, the inputs and the family's own checks. A catalog variant is trusted by name; a placed file is asked what it is, from its header alone, because its name says nothing (empty when it cannot tell).</summary>
    private static string VariantOf(AudioModelSelector selector, IMusicRecipe recipe) =>
        selector.LocalPath is null ? selector.Variant : recipe.VariantOf(selector.LocalPath) ?? string.Empty;

    /// <summary>The result notes: the three facts every run has, the settings the family did not read, then the model's own notes, which never shadow either.</summary>
    internal static Dictionary<string, string> BuildMeta(string key, int seed, MusicAudio audio, IReadOnlyList<string> ignored,
        WavSampleFormat wavFormat = WavSampleFormat.Pcm16, IReadOnlyList<string>? scoreWarnings = null, IReadOnlyDictionary<string, string>? stepNotes = null)
    {
        Dictionary<string, string> meta = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["model"] = key,
            ["seed"] = seed.ToString(CultureInfo.InvariantCulture),
            ["channels"] = audio.Right is null ? "1" : "2",
        };
        if (ignored.Count > 0)
        {
            meta[IgnoredInputsKey] = string.Join(",", ignored);
        }
        if (scoreWarnings is { Count: > 0 })
        {
            meta[ScoreWarningsKey] = string.Join("\n", scoreWarnings);
        }
        if (wavFormat != WavSampleFormat.Pcm16)
        {
            meta[WavFormatKey] = wavFormat.ToString().ToLowerInvariant();
        }
        if (stepNotes is { Count: > 0 })
        {
            foreach ((string name, string value) in stepNotes) meta.TryAdd(name, value);
        }
        if (audio.Meta is { Count: > 0 } extra)
        {
            foreach ((string name, string value) in extra) meta.TryAdd(name, value);
        }
        return meta;
    }

    /// <summary>Refuses a sample format no one defined (a number from JSON or a cast) before any model loads.</summary>
    internal static void RequireKnownWavFormat(MusicRequest request)
    {
        if (request.WavFormat is { } format && !Enum.IsDefined(format))
        {
            throw new ArgumentException(
                $"WavFormat {(int)format} is not a sample format. Choose one of: {string.Join(", ", Enum.GetNames<WavSampleFormat>())}.",
                nameof(request));
        }
    }

    /// <summary>Releases the tick the throttle holds when a run ends by an exception or a cancel, so the caller sees the last position.</summary>
    private static async Task<T> FlushOnFailure<T>(ThrottledProgress? throttle, Func<Task<T>> work)
    {
        try
        {
            return await work().ConfigureAwait(false);
        }
        catch
        {
            throttle?.Flush();
            throw;
        }
    }

    /// <summary>The stages of a score-only run: the score, after a loading stage when the model is not resident.</summary>
    internal static IReadOnlyList<(string Name, double Weight)> SymbolicStages(bool resident)
        => WithLoading([(MusicStageNames.Score, 1)], resident);

    /// <summary>The family's stages for this run; a run that has to load the model first starts with a loading stage.</summary>
    internal static IReadOnlyList<(string Name, double Weight)> RunStages(MusicModelDescriptor descriptor, MusicRequest request, bool resident)
    {
        return WithLoading(descriptor.Stages(request), resident);
    }

    /// <summary>Puts a loading stage first when the model is not resident. Its weight is set from the other weights so it holds <see cref="LoadingShare"/> of the total whatever they sum to.</summary>
    private static IReadOnlyList<(string Name, double Weight)> WithLoading(IReadOnlyList<(string Name, double Weight)> stages, bool resident)
    {
        if (resident)
            return stages;
        double loading = stages.Sum(s => s.Weight) * LoadingShare / (1 - LoadingShare);
        return [(MusicStageNames.Loading, loading), .. stages];
    }

    /// <inheritdoc/>
    public Task<ScorePlanResult> PlanScoreAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default,
        IProgress<StepPreview>? progress = null)
        => RunSymbolicAsync(spec, request, "plan a score",
            (runner, backend, req, staged, ct) => runner.PlanScore(backend, req, staged, ct), cancel, reportsProgress: true, progress, plansScore: true);

    /// <inheritdoc/>
    public Task<ScorePlanResult> BudgetAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default)
        => RunSymbolicAsync(spec, request, "report a context budget",
            (runner, _, req, _, _) => runner.Budget(req), cancel, reportsProgress: false, progress: null, plansScore: false);

    /// <summary>Shared path for the symbolic passes. It deliberately does not go through
    /// <see cref="GenerateAsync"/>: neither produces audio, and that method rejects a silent result.</summary>
    private Task<ScorePlanResult> RunSymbolicAsync(ModelSpec spec, MusicRequest request, string what,
        Func<IMusicRunner, IBackend, MusicRequest, StagedProgress?, CancellationToken, ScorePlanResult?> run, CancellationToken cancel,
        bool reportsProgress, IProgress<StepPreview>? progress, bool plansScore)
    {
        CheckedRequest checkedRequest = Check(spec, request, what);
        AudioModelSelector selector = checkedRequest.Selector;
        IReadOnlyList<string> ignored = checkedRequest.Ignored;
        IReadOnlyList<string> scoreWarnings = checkedRequest.ScoreWarnings;
        request = checkedRequest.Request;
        LogIgnored(selector.Id, ignored);
        LogScoreWarnings(selector.Id, scoreWarnings);
        if (checkedRequest.Steps.Any)
        {
            return SymbolicWithScoreAsync(spec, checkedRequest, what, plansScore, reportsProgress, progress, cancel);
        }
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        IBackend backend = _engine.Backend;
        MusicLoadContext loadContext = BuildLoadContext(backend, request, descriptor.SupportsLayerSharding);
        string checkpointKey = descriptor.CacheKey(selector);
        string key = checkpointKey + loadContext.CacheSuffix();
        ThrottledProgress? throttle = reportsProgress ? new ThrottledProgress(progress ?? new LoggedProgress(LogTag)) : null;

        return _engine.AudioRuntime.RunAsync(backend, Job(key, checkpointKey, loadContext, request), ct => FlushOnFailure(throttle, async () =>
        {
            bool resident = _engine.AudioRuntime.Music.IsResident(key);
            StagedProgress? staged = throttle is null ? null : new StagedProgress(SymbolicStages(resident), throttle);
            if (!resident)
                staged?.Report(MusicStageNames.Loading, 0, 1);
            IMusicRunner runner = await _engine.AudioRuntime.Music
                .GetOrLoadAsync(key, token => LoadRunner(descriptor, loadContext, selector, token), ct).ConfigureAwait(false);
            ct.ThrowIfCancellationRequested();
            long started = Environment.TickCount64;
            ScorePlanResult result = run(runner, backend, request, staged, ct)
                ?? throw new NotSupportedException($"The music model '{selector.Id}' cannot {what}.");
            Logs.Verbose($"[Audio][Music] {what} for {key} in {Environment.TickCount64 - started}ms "
                + $"({result.ScoreTokens} score tokens, {result.BudgetSeconds:0.0}s of audio budget).");
            staged?.Complete();
            if (plansScore && request.SaveStages && descriptor.StageSchema is { } stageSchema)
            {
                result = result with { StageBundle = MusicStageRun.Bundle(stageSchema, runner.StageIdentity, request, result.Outputs), Outputs = null };
            }
            if (ignored.Count > 0) result = result with { IgnoredInputs = ignored };
            return scoreWarnings.Count == 0 ? result : result with { ScoreWarnings = scoreWarnings };
        }), cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null);
    }

    /// <summary>Refuse unsupported constraints before a stage bundle is opened, cover is transcribed
    /// or secondary backend is constructed. Unrestricted validation does not resolve Auto.</summary>
    private MusicRequest ResolveMemory(AudioModelSelector selector, MusicRequest request)
    {
        if (request.Memory is null && _engine.MemoryPolicy is null) return request;
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(request.Memory);
        if (memory.RamLimitBytes is long limit && IsMusicGenSmall(selector) && !_engine.PrimaryIsGpu)
            CheckMusicGenLimit(selector, request, memory, limit);
        AudioRuntime.ValidateConstraints(memory);
        if (memory.Prefetch == "on")
            throw new NotSupportedException("Music runners do not implement explicit weight prefetch.");
        bool split = memory.Mode == "split" || memory.SplitMode == "layer";
        bool sharded = _engine.Placement.ShardDevices.Count >= 2 && MusicCatalog.Resolve(selector.Id).SupportsLayerSharding;
        if (sharded && !memory.AllowsMultiGpu)
            throw new ArgumentException("The configured music layer split conflicts with multi-GPU disabled.");
        if (sharded && (memory.Devices is not null || !memory.AllowsCpuCompute || !memory.AllowsCpuFallback || split))
            ValidateMusicStages(_engine.Placement.ShardDevices, memory, split);
        if (split || memory.Mode == "gpu" || !memory.AllowsCpuOffload || memory.ConstrainsVram)
            ValidateMusicDevice(memory, _engine.PrimaryIsGpu, sharded);
        return request with { Memory = memory };
    }

    private static void ValidateMusicDevice(MemoryPolicy memory, bool gpu, bool sharded)
    {
        AudioRuntime.ValidateDevicePolicy(memory, gpu, sharded);
        // Repository sizes are a switch heuristic. They do not describe dtype conversions,
        // independently loaded conditioners or which weights coexist on the device.
        if ((gpu || sharded) && memory.ConstrainsVram)
            throw new NotSupportedException("Music runners cannot verify the requested VRAM limit or reserve for all stages.");
    }

    private void ValidateMusicStages(IReadOnlyList<string> selectors, MemoryPolicy memory, bool split)
    {
        HashSet<string> devices = new(StringComparer.Ordinal);
        foreach (string selector in selectors)
        {
            string device = BackendFactory.CanonicalDeviceKey(selector);
            // With only a request policy a bare Vulkan secondary is ranked by the backend,
            // not pinned to ordinal zero. Do not open it to find out whether it was allowed.
            if (_engine.MemoryPolicy is null && memory.Devices is not null && BackendFactory.Kind(device) == "vulkan"
                && !BackendFactory.HasExplicitOrdinal(selector))
                throw new ArgumentException("Select explicit Vulkan ordinals for music stages when restricting GPUs.");
            MemoryDevices.RequireAllowed(device, memory);
            if (device != "cpu") devices.Add(device);
            else if (!memory.AllowsCpuFallback && BackendFactory.Kind(selector) == "auto")
                throw new ArgumentException("A music stage resolved to CPU but CPU fallback is disabled.");
        }
        if (split && devices.Count < 2)
            throw new NotSupportedException("The requested audio split requires at least two distinct GPU stages.");
    }

    /// <summary>The runtime job for <paramref name="key"/>'s runner, its weights sized from what the descriptor's
    /// <paramref name="checkpointKey"/> names before any <c>|</c>: a placed checkpoint file or folder, or a downloaded
    /// repo. A layer-split load spreads its weights over several devices, so the whole checkpoint is no one device's need.</summary>
    private AudioJob Job(string key, string checkpointKey, MusicLoadContext loadContext, MusicRequest request, long? footprint = null)
    {
        if (loadContext.IsSharded)
        {
            return new AudioJob(_engine.AudioRuntime.Music, key) { Memory = request.Memory };
        }
        int bar = checkpointKey.IndexOf('|');
        string weights = bar < 0 ? checkpointKey : checkpointKey[..bar];
        return new AudioJob(_engine.AudioRuntime.Music, key, () => footprint ?? AudioWeightFootprint.Estimate(weights, "music"))
        {
            Memory = request.Memory,
        };
    }

    /// <summary>Builds the load-time context: single-device Q4_K (byte-identical to pre-placement behavior) unless the engine placement has ≥2 <c>ShardDevices</c>, in which case the big-LM loaders (YuE) get the resolved shard backends and default to un-quantized weights pooled across them.</summary>
    internal MusicLoadContext BuildLoadContext(IBackend primary, MusicRequest request, bool supportsLayerSharding = true)
    {
        IReadOnlyList<string> shardDevices = _engine.Placement.ShardDevices;
        bool sharded = supportsLayerSharding && shardDevices.Count >= 2;
        if (request.Memory is { } memory)
        {
            MemoryDevices.ValidateBackend(primary, memory);
            ValidateMusicDevice(memory, primary.Device.IsGpu, sharded);
        }
        List<(string Selector, IBackend Backend)>? stages = null;
        if (sharded)
        {
            stages = new List<(string, IBackend)>(shardDevices.Count);
            foreach (string device in shardDevices)
            {
                stages.Add((device, _engine.EnsureBackend(device)));
            }
        }
        return new MusicLoadContext
        {
            Backend = primary,
            ShardStages = stages,
            ShardRatios = sharded ? _engine.Placement.ShardRatios : null,
            LmQuant = AudioLmQuantPolicy.Resolve(sharded),
            Loras = request.Loras,
        };
    }

    /// <summary>Fills the request's unset fields from the family's recipe. A placed checkpoint's variant is not trusted for
    /// its defaults: the loader reads the checkpoint, because ACE-Step's v1 and 1.5 pipelines take different values.</summary>
    private static MusicRequest WithRecipeDefaults(AudioModelSelector selector, IMusicRecipe recipe, string variant, MusicConstraints constraints, MusicRequest request)
    {
        MusicDefaults defaults = selector.LocalPath is null ? recipe.DefaultsFor(selector.Variant) : recipe.Defaults;
        MusicRequest resolved = defaults.Apply(request);
        RejectInvalidTunables(resolved);
        MusicRequestValidator.CheckDuration(selector.Id, constraints, resolved);
        recipe.ValidateRequest(resolved, variant);
        return resolved;
    }

    /// <summary>Refuses a step count or guidance scale no sampler can run, and a word that names no cleanup level, by name,
    /// instead of passing it to the pipeline or quietly substituting the recipe's value.</summary>
    internal static void RejectInvalidTunables(MusicRequest request)
    {
        if (request.InferSteps is int steps && steps < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MusicRequest.InferSteps), steps,
                "Music steps must be at least 1; leave it unset to use the model's default.");
        }
        // Zero is refused too: the loaders used to read 0 as "use the default", so it never ran as guidance 0.
        if (request.CfgScale is double cfg && (!double.IsFinite(cfg) || cfg <= 0))
        {
            throw new ArgumentOutOfRangeException(nameof(MusicRequest.CfgScale), cfg,
                "Music guidance must be finite and above 0; leave it unset to use the model's default.");
        }
        if (request.Duration is double seconds && (!double.IsFinite(seconds) || seconds <= 0))
        {
            throw new ArgumentOutOfRangeException(nameof(MusicRequest.Duration), seconds,
                "Music duration must be a positive number of seconds; leave it unset to use the model's default.");
        }
        _ = AudioCleanupSettings.Parse(request.Cleanup);
    }

    /// <summary>Refuses two editing modes at once. Which families have an edit path is each recipe's <see cref="MusicInputs"/> declaration, checked by <see cref="MusicRequestValidator"/>. <b>Parity-pending:</b> the ACE-Step edit modes have not been validated against real weights, and cover approximates upstream's FSQ-detokenized 5 Hz hints with raw 25 Hz Oobleck latents.</summary>
    private static void ValidateEditingModes(MusicRequest request)
    {
        int selected = (request.Continuation is not null ? 1 : 0) + (request.Repaint is not null ? 1 : 0)
            + (request.Cover is not null ? 1 : 0);
        if (selected == 0)
        {
            return;
        }
        if (selected > 1)
        {
            string set = string.Join(", ",
                new[]
                {
                    request.Continuation is not null ? "Continuation" : null,
                    request.Repaint is not null ? "Repaint" : null,
                    request.Cover is not null ? "Cover" : null,
                }.Where(name => name is not null));
            throw new ArgumentException(
                $"Music editing modes are mutually exclusive, but {set} were all supplied — set exactly one.", nameof(request));
        }
    }

    private static IMusicRecipe ResolveRecipe(AudioModelSelector selector) =>
        MusicRecipeRegistry.Resolve(selector.Id)
            ?? throw new NotSupportedException($"No music recipe is registered for '{selector.Id}'.");

    /// <summary>One warning for the whole request, so a long list of unread settings is one line in the log.</summary>
    internal static void LogIgnored(string modelId, IReadOnlyList<string> ignored)
    {
        if (ignored.Count > 0)
        {
            Logs.Warning($"[Audio][Music] The '{modelId}' family does not read {string.Join(", ", ignored)}; they were ignored.");
        }
    }

    /// <summary>One warning for the whole score, so a long list of problems is one line in the log.</summary>
    internal static void LogScoreWarnings(string modelId, IReadOnlyList<string> problems)
    {
        if (problems.Count > 0)
        {
            Logs.Warning($"[Audio][Music] The score given to the '{modelId}' family has {problems.Count} problem(s) and is used as written: {string.Join(" ", problems)}");
        }
    }
}
