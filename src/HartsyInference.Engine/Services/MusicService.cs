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
        ArgumentNullException.ThrowIfNull(request);
        if (!HasPromptOrConditioning(spec, request))
        {
            throw new ArgumentException("No prompt, genre, video or reference audio supplied to generate music.", nameof(request));
        }
        // SwarmUI's 2026-09-01 prompt-parser update now resolves <weight[N]:text>/<alternate:...>/<fromto[N]:...>
        // as literal tags in the final prompt text handed to every backend, in place of the Comfy-native
        // (word:1.5)/[a|b]/[a:b:N] syntax it used to emit. Flatten them here — MusicService has no existing
        // defaults/resolution layer to hook this into, so this is the request's one normalization point before
        // any model reads it. All three prose fields need it: for ACE-Step/YuE/HeartMuLa/MiniMax Music 3, Genre
        // is itself a free-text style/caption prompt (not an enum), Prompt carries lyrics, and LmNegativePrompt
        // is ACE-Step's LM planner negative prompt. No music model reaches a per-token CLIP conditioning
        // sequence, so this is purely a tag-leak cleanup, not real weighting (same as video).
        request = request with
        {
            Prompt = PromptTagFlattening.Flatten(request.Prompt, weightsAsParens: false),
            Genre = PromptTagFlattening.Flatten(request.Genre, weightsAsParens: false),
            LmNegativePrompt = PromptTagFlattening.Flatten(request.LmNegativePrompt, weightsAsParens: false),
        };
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        ValidateEditingModes(request, selector.Id);
        request = WithRecipeDefaults(selector, request);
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
            Dictionary<string, string> meta = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["model"] = key,
                ["seed"] = request.Seed.ToString(CultureInfo.InvariantCulture),
                ["channels"] = audio.Right is null ? "1" : "2",
            };
            // The model's own notes go in last but never shadow the three facts above.
            if (audio.Meta is { Count: > 0 } extra)
            {
                foreach ((string name, string value) in extra) meta.TryAdd(name, value);
            }
            return new AudioResult
            {
                Data = AudioClipCodec.EncodeWav(audio.Left, audio.Right, runner.SampleRate),
                Format = "wav",
                DurationSeconds = seconds,
                SampleRate = runner.SampleRate,
                Meta = meta,
            };
        }, cancel, stageBackends: loadContext.ShardStages is { Count: >= 2 } stages ? [.. stages.Select(s => s.Backend)] : null);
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
        ArgumentNullException.ThrowIfNull(request);
        request = request with
        {
            Prompt = PromptTagFlattening.Flatten(request.Prompt, weightsAsParens: false),
            Genre = PromptTagFlattening.Flatten(request.Genre, weightsAsParens: false),
        };
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        request = WithRecipeDefaults(selector, request);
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
            return result;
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
    private static MusicRequest WithRecipeDefaults(AudioModelSelector selector, MusicRequest request)
    {
        IMusicRecipe recipe = MusicRecipeRegistry.Resolve(selector.Id)
            ?? throw new NotSupportedException($"No music recipe is registered for '{selector.Id}'.");
        MusicDefaults defaults = selector.LocalPath is null ? recipe.DefaultsFor(selector.Variant) : recipe.Defaults;
        MusicRequest resolved = defaults.Apply(request);
        RejectInvalidTunables(resolved);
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

    /// <summary>Gates the audio-conditioned editing modes: they are mutually exclusive, and only ACE-Step 1.5 has an edit path (its DiT reads <c>context_latents = [src_latent ‖ chunk_mask]</c>) — every other music family is text-conditioned only and is refused by name. ACE-Step requests fall through to <c>AceStepMusicModel</c>, which decodes the clip and builds the src/mask/start-sigma plan. <b>Parity-pending:</b> the edit modes have not been validated against real weights, and cover approximates upstream's FSQ-detokenized 5 Hz hints with raw 25 Hz Oobleck latents.</summary>
    private static void ValidateEditingModes(MusicRequest request, string modelId)
    {
        int selected = (request.Continuation is not null ? 1 : 0) + (request.Repaint is not null ? 1 : 0)
            + (request.Cover is not null ? 1 : 0);
        if (selected == 0)
        {
            return;
        }
        string mode = request.Continuation is not null ? "Continuation"
            : request.Repaint is not null ? "Repaint"
            : "Cover";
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
        if (!string.Equals(modelId, AudioWeightsCatalog.AceStepId, StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException(
                $"Music '{mode.ToLowerInvariant()}' is an ACE-Step-only editing mode; the '{modelId}' family "
                + "(MusicGen / AudioGen / YuE / HeartMuLa / MiniMax Music 3) has no audio-conditioned edit path in this engine. "
                + "Drop the Continuation/Repaint/Cover input or select 'acestep'.");
        }
    }
}
