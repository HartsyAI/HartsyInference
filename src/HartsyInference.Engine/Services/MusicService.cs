using System.Globalization;
using HartsyInference.Audio.Dsp.Cleanup;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Text-to-music service: picks a descriptor from the model spec and runs the generation on the shared audio device under the generation lock. Covers MusicGen, AudioGen, ACE-Step, YuE, and HeartMuLa.</summary>
public sealed class MusicService : IMusicService
{
    /// <summary>The result note naming the settings the family did not read.</summary>
    internal const string IgnoredInputsKey = "ignoredInputs";

    private readonly InferenceEngine _engine;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal MusicService(InferenceEngine engine) => _engine = engine;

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
        request = checkedRequest.Request;
        LogIgnored(selector.Id, ignored);
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        IBackend backend = _engine.Backend;
        MusicLoadContext loadContext = BuildLoadContext(backend, request);
        string checkpointKey = descriptor.CacheKey(selector);
        string key = checkpointKey + loadContext.CacheSuffix();

        return _engine.AudioRuntime.RunAsync(backend, Job(key, checkpointKey, loadContext), async ct =>
        {
            IMusicRunner runner = await _engine.AudioRuntime.Music
                .GetOrLoadAsync(key, token => descriptor.LoadAsync(loadContext, selector, token), ct).ConfigureAwait(false);
            ct.ThrowIfCancellationRequested();
            long started = Environment.TickCount64;
            MusicAudio audio = runner.Synthesize(backend, request, ct);
            if (audio.Left is null || audio.Left.Length == 0)
            {
                throw new InvalidOperationException("The music model produced no audio.");
            }
            double seconds = AudioClipCodec.Seconds(audio.Left.Length, runner.SampleRate);
            Logs.Verbose($"[Audio][Music] Generated {seconds:0.0}s @ {runner.SampleRate} Hz "
                + $"({(audio.Right is null ? "mono" : "stereo")}) in {Environment.TickCount64 - started}ms.");
            return new AudioResult
            {
                Data = AudioClipCodec.EncodeWav(audio.Left, audio.Right, runner.SampleRate),
                Format = "wav",
                DurationSeconds = seconds,
                SampleRate = runner.SampleRate,
                Meta = BuildMeta(key, request.Seed, audio, ignored),
            };
        }, cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null);
    }

    /// <inheritdoc/>
    public void Validate(ModelSpec spec, MusicRequest request, bool scoreOnly = false)
        => Check(spec, request, scoreOnly ? "plan a score" : null);

    /// <summary>What the request check settled: the family, the request with the recipe's defaults applied, and the inputs it does not read.</summary>
    private readonly record struct CheckedRequest(AudioModelSelector Selector, MusicRequest Request, IReadOnlyList<string> Ignored);

    /// <summary>The one request check behind <see cref="Validate"/>, <see cref="GenerateAsync"/>, <see cref="PlanScoreAsync"/> and <see cref="BudgetAsync"/>: it resolves the
    /// family, its limits and inputs, and the defaults, and opens no backend, loads nothing and logs nothing. <paramref name="scoreWhat"/> is set for a score pass, which a family with no score planning refuses.</summary>
    private static CheckedRequest Check(ModelSpec spec, MusicRequest request, string? scoreWhat)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (scoreWhat is null && !HasPromptOrConditioning(spec, request))
        {
            throw new ArgumentException("No prompt, genre, video or reference audio supplied to generate music.", nameof(request));
        }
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
        request = WithRecipeDefaults(selector, recipe, variant, constraints, request);
        return new CheckedRequest(selector, request, ignored);
    }

    /// <summary>The variant the request runs under, resolved once for the limits, the inputs and the family's own checks. A catalog variant is trusted by name; a placed file is asked what it is, from its header alone, because its name says nothing (empty when it cannot tell).</summary>
    private static string VariantOf(AudioModelSelector selector, IMusicRecipe recipe) =>
        selector.LocalPath is null ? selector.Variant : recipe.VariantOf(selector.LocalPath) ?? string.Empty;

    /// <summary>The result notes: the three facts every run has, the settings the family did not read, then the model's own notes, which never shadow either.</summary>
    internal static Dictionary<string, string> BuildMeta(string key, int seed, MusicAudio audio, IReadOnlyList<string> ignored)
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
        if (audio.Meta is { Count: > 0 } extra)
        {
            foreach ((string name, string value) in extra) meta.TryAdd(name, value);
        }
        return meta;
    }

    /// <inheritdoc/>
    public Task<ScorePlanResult> PlanScoreAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default)
        => RunSymbolicAsync(spec, request, "plan a score",
            (runner, backend, req, ct) => runner.PlanScore(backend, req, ct), cancel);

    /// <inheritdoc/>
    public Task<ScorePlanResult> BudgetAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default)
        => RunSymbolicAsync(spec, request, "report a context budget",
            (runner, _, req, _) => runner.Budget(req), cancel);

    /// <summary>Shared path for the symbolic passes. It deliberately does not go through
    /// <see cref="GenerateAsync"/>: neither produces audio, and that method rejects a silent result.</summary>
    private Task<ScorePlanResult> RunSymbolicAsync(ModelSpec spec, MusicRequest request, string what,
        Func<IMusicRunner, IBackend, MusicRequest, CancellationToken, ScorePlanResult?> run, CancellationToken cancel)
    {
        CheckedRequest checkedRequest = Check(spec, request, what);
        AudioModelSelector selector = checkedRequest.Selector;
        IReadOnlyList<string> ignored = checkedRequest.Ignored;
        request = checkedRequest.Request;
        LogIgnored(selector.Id, ignored);
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        IBackend backend = _engine.Backend;
        MusicLoadContext loadContext = BuildLoadContext(backend, request);
        string checkpointKey = descriptor.CacheKey(selector);
        string key = checkpointKey + loadContext.CacheSuffix();

        return _engine.AudioRuntime.RunAsync(backend, Job(key, checkpointKey, loadContext), async ct =>
        {
            IMusicRunner runner = await _engine.AudioRuntime.Music
                .GetOrLoadAsync(key, token => descriptor.LoadAsync(loadContext, selector, token), ct).ConfigureAwait(false);
            ct.ThrowIfCancellationRequested();
            long started = Environment.TickCount64;
            ScorePlanResult result = run(runner, backend, request, ct)
                ?? throw new NotSupportedException($"The music model '{selector.Id}' cannot {what}.");
            Logs.Verbose($"[Audio][Music] {what} for {key} in {Environment.TickCount64 - started}ms "
                + $"({result.ScoreTokens} score tokens, {result.BudgetSeconds:0.0}s of audio budget).");
            return ignored.Count == 0 ? result : result with { IgnoredInputs = ignored };
        }, cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null);
    }

    /// <summary>The runtime job for <paramref name="key"/>'s runner, its weights sized from what the descriptor's
    /// <paramref name="checkpointKey"/> names before any <c>|</c>: a placed checkpoint file or folder, or a downloaded
    /// repo. A layer-split load spreads its weights over several devices, so the whole checkpoint is no one device's need.</summary>
    private AudioJob Job(string key, string checkpointKey, MusicLoadContext loadContext)
    {
        if (loadContext.IsSharded)
        {
            return new AudioJob(_engine.AudioRuntime.Music, key);
        }
        int bar = checkpointKey.IndexOf('|');
        string weights = bar < 0 ? checkpointKey : checkpointKey[..bar];
        return new AudioJob(_engine.AudioRuntime.Music, key, () => AudioWeightFootprint.Estimate(weights, "music"));
    }

    /// <summary>Builds the load-time context: single-device Q4_K (byte-identical to pre-placement behavior) unless the engine placement has ≥2 <c>ShardDevices</c>, in which case the big-LM loaders (YuE) get the resolved shard backends and default to un-quantized weights pooled across them.</summary>
    private MusicLoadContext BuildLoadContext(IBackend primary, MusicRequest request)
    {
        IReadOnlyList<string> shardDevices = _engine.Placement.ShardDevices;
        bool sharded = shardDevices.Count >= 2;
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
}
