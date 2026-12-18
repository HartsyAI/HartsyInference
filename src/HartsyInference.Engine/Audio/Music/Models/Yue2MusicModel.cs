using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>YuE2 — lyrics- and style-conditioned song generation with an editable score, up to six minutes of
/// 48 kHz stereo. A Qwen3-geometry LM plans an ABC transcription and emits one semantic codec token per 25 Hz
/// frame; a second stack of the same geometry but its own weights flow-matches 64-channel acoustic latents while
/// attending to the first model's per-layer KV cache; an Oobleck VAE decodes those to audio.
///
/// <para>Despite the name this shares no architecture with <see cref="YueMusicModel">YuE v1</see> — different
/// stack, different tokenizer, different codec, different sample rate. See
/// <c>docs/Research/YUE2_ARCHITECTURE.md</c>.</para>
///
/// <para>The whole model is one file: the Comfy-Org repack carries the AR stack, the acoustic stack, the VAE and
/// even the tokenizer, so there is no subfolder fetching and no side assets. Weights are CC BY-NC 4.0.</para></summary>
internal static class Yue2MusicModel
{
    private const string DefaultRepo = "Comfy-Org/YuE2";
    private const string Bf16File = "checkpoints/yue2_3b_bf16.safetensors";
    private const string Int8ConvRotFile = "checkpoints/yue2_3b_int8_convrot.safetensors";
    private const string Category = "music";

    /// <summary>The checkpoint participates in the cache key so switching files never serves the previous one's
    /// runner.</summary>
    internal static MusicModelDescriptor Descriptor { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        CacheKey = selector => $"yue2|{ResolveFile(selector.Variant)}|{selector.LocalPath ?? ""}",
        LoadAsync = (context, selector, cancel) => LoadAsync(context, ResolveFile(selector.Variant), selector.LocalPath, cancel),
        Stages = Stages,
        StageSchema = Yue2StageSchema.Schema,
        ResumeFootprintBytes = stage => stage == Yue2StageSchema.Decode ? Yue2LegacyVae.Size : null,
        FetchDecoderAsync = (name, cancel) => string.Equals(name, LegacyDecoder, StringComparison.OrdinalIgnoreCase)
            ? Yue2LegacyVae.FetchAsync(cancel)
            : throw new ArgumentException($"'{name}' is not a YuE2 decoder.", nameof(name)),
    };

    /// <summary>The name of the legacy VAE decoder in <see cref="MusicRequest.Decoder"/>.</summary>
    internal const string LegacyDecoder = Yue2LegacyVae.Name;

    /// <summary>The stages a run reports: the score only when the run plans it, so the count matches what is ticked. Weights are estimates, not measurements.</summary>
    internal static IReadOnlyList<(string Name, double Weight)> Stages(MusicRequest request)
        => request.Resume is { } resume ? [.. Yue2StageSchema.RunStages(resume.Stage).Select(name => (name, StageWeight(name)))]
        : Yue2RequestMapping.Build(request).PlansScore
            ? [(MusicStageNames.Score, 10), (MusicStageNames.Semantic, 45), (MusicStageNames.Acoustic, 40), (MusicStageNames.Decode, 5)]
            : [(MusicStageNames.Semantic, 45), (MusicStageNames.Acoustic, 40), (MusicStageNames.Decode, 5)];

    private static double StageWeight(string name) => name switch
    {
        MusicStageNames.Semantic => 45,
        MusicStageNames.Acoustic => 40,
        _ => 5,
    };

    /// <summary>Maps a variant suffix to one of the two published checkpoint files.</summary>
    /// <remarks>Both builds load through the same container: <c>int8_convrot</c>'s <c>.weight_scale</c> and
    /// <c>.comfy_quant</c> companions fold onto the weights before conversion, the projections stay packed at one byte
    /// per parameter on a backend with an int8 path, and <see cref="QuantizedWeightPolicy"/> widens them on one
    /// without. An unrecognised suffix is the BF16 release.</remarks>
    internal static string ResolveFile(string variant)
    {
        string lower = (variant ?? string.Empty).Trim().ToLowerInvariant();
        bool int8 = lower.Contains("int8", StringComparison.Ordinal) || lower.Contains("convrot", StringComparison.Ordinal);
        return int8 ? Int8ConvRotFile : Bf16File;
    }

    /// <summary>The pipeline's phase name as the stage table spells it.</summary>
    private static string StageName(string phase) => phase == "plan" ? MusicStageNames.Score : phase;

    private static async Task<IMusicRunner> LoadAsync(MusicLoadContext context, string file, string? localPath, CancellationToken cancel)
    {
        // An explicitly placed checkpoint wins; otherwise take the conventional local directory if it is already
        // populated, and only then reach for the hub — the file is 7.8 GB and a second copy helps nobody.
        string path = localPath is { Length: > 0 } && File.Exists(localPath)
            ? localPath
            : LocatePlaced(file, context.LmQuant) ?? await AudioModelCache.GetAsync(DefaultRepo, file, Category, ct: cancel).ConfigureAwait(false);

        Logs.Info($"[YuE2] loading {path}");
        // One container for either format, and the fold that attaches a quantized weight's scale has to run before
        // the converter renames anything — a converter renames `.weight` and has no rule for `.weight_scale`.
        // A failed load frees what it built, newest first: the VAE, the acoustic stack, the AR stack, then the weights and the container.
        using LoadScope scope = new();
        CheckpointSource source = scope.Add(CheckpointSource.Open(path));
        if (!Yue2CheckpointConverter.IsComfyCheckpoint(source.Header.Descriptors))
        {
            throw new NotSupportedException(
                $"'{path}' is not a YuE2 checkpoint. Expected the Comfy-Org single-file repack "
                + "(text_encoders. / model.diffusion_model. / vae. prefixes).");
        }
        Yue2Weights weights = scope.Add(Yue2CheckpointConverter.Convert(source.Weights));
        return Build(context, scope, source, weights, Yue2Config.V1, OobleckConfig.Yue2, CheckpointIdentity.Of(path));
    }

    /// <summary>Merges the request's LoRAs into the converted stacks, prepares them for the backend, builds the model and hands every part to the runner. The scope frees what was built if any step fails.</summary>
    /// <param name="source">What the weights borrow from; the runner disposes it with the rest.</param>
    internal static IMusicRunner Build(MusicLoadContext context, LoadScope scope, IDisposable? source, Yue2Weights weights,
        Yue2Config config, OobleckConfig vaeConfig, CheckpointIdentity? identity = null)
    {
        // Before the preparation: a dense weight is patched in place, and an int8 one keeps its bytes and carries the delta, which a widening copy keeps.
        ModelAssets.Lora.LoraStack? loras = scope.Add(MusicLoras.Merge(context, "YuE2", weights.Ar, weights.Nar));

        // Both stacks run on the primary backend — YuE2 reads no ShardStages — so any quant it has no packed-weight
        // kernel for widens here rather than failing inside the first GEMM, minutes into a song.
        QuantizedWeightPolicy.PreparedWeights preparedAr =
            scope.Add(QuantizedWeightPolicy.PrepareForBackend(weights.Ar, context.Backend));
        QuantizedWeightPolicy.PreparedWeights preparedNar =
            scope.Add(QuantizedWeightPolicy.PrepareForBackend(weights.Nar, context.Backend));

        Yue2Tokenizer tokenizer = new Yue2Tokenizer(weights.TokenizerJson);
        Yue2ArLm ar = scope.Add(new Yue2ArLm(config));
        ar.LoadWeights(weights.Ar);
        Yue2AcousticTransformer acoustic = scope.Add(new Yue2AcousticTransformer(config));
        acoustic.LoadWeights(weights.Nar);
        OobleckVae vae = scope.Add(new OobleckVae(vaeConfig));
        vae.LoadWeights(weights.Vae);
        Yue2Pipeline pipeline = new Yue2Pipeline(config, tokenizer, ar, acoustic, vae);
        Yue2DecoderCache decoders = new(pipeline, weights.Vae);
        IDisposable held = new CompositeDisposable(loras, preparedAr, preparedNar, weights, source);
        scope.Commit();

        MusicAudio Synth(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            Yue2Request yue2 = Yue2RequestMapping.Build(request);
            Yue2Resume? resume = request.Resume is { } saved
                ? new Yue2Resume(Yue2StageSchema.StageOf(saved.Stage), Yue2StageSchema.ToStages(saved.Bundle.Outputs)) : null;
            OobleckVae? decoder = request.DecoderFile is { } decoderFile ? decoders.Get(backend, decoderFile) : null;
            Yue2Result result = pipeline.Generate(backend, yue2,
                progress is null ? null : (stage, done, total) => progress.Report(StageName(stage), done, total), ct, resume, decoder);
            if (result.BudgetSeconds < yue2.MaxDurationSeconds - 0.001)
            {
                Logs.Warning($"[YuE2] the prompt and score left room for only {result.BudgetSeconds:F1}s of the "
                    + $"{yue2.MaxDurationSeconds:F1}s requested; shorten the lyrics or the score for a longer song.");
            }
            if (result.SemanticTruncated)
            {
                Logs.Warning("[YuE2] the song reached its token budget before ending naturally; raise the duration for a complete take.");
            }
            // A caller asking for a duration the token budget cannot cover gets a song that stops mid-phrase, so both
            // truncation flags travel with the audio rather than only reaching a server-side log.
            Dictionary<string, string> meta = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["truncated"] = result.SemanticTruncated ? "true" : "false",
                ["abcTruncated"] = result.AbcTruncated ? "true" : "false",
                // What the context actually granted. Below the requested duration means the prompt ate the budget,
                // which is otherwise indistinguishable from the model simply choosing to end early.
                ["budgetSeconds"] = result.BudgetSeconds.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture),
            };
            if (result.Abc is { Length: > 0 } score) meta["abc"] = score;
            StageOutputs? stages = request.SaveStages && result.Stages is { } made ? Yue2StageSchema.ToOutputs(made, config.LatentDim) : null;
            return MusicAudio.Stereo(result.Left, result.Right) with { Meta = meta, Stages = stages };
        }

        // Planning is the whole song's first pass and costs seconds where the render costs minutes, so it is worth
        // asking for alone: the score comes back editable and goes in again through MusicRequest.Yue2Abc.
        ScorePlanResult Plan(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            Yue2Request yue2 = Yue2RequestMapping.Build(request);
            (string abc, int[] ids, bool truncated) = pipeline.PlanScore(backend, yue2,
                progress is null ? null : (done, total) => progress.Report(MusicStageNames.Score, done, total), ct);
            // Budget the score we just wrote, not the empty one the request came in with.
            Yue2Budget budget = pipeline.BudgetFor(yue2 with { Abc = abc });
            if (truncated)
            {
                Logs.Warning("[YuE2] the score reached its token budget before ending naturally.");
            }
            StageOutputs? outputs = request.SaveStages
                ? Yue2StageSchema.ToOutputs(new Yue2Stages { ScoreText = abc, ScoreIds = ids, ScoreTruncated = truncated }, config.LatentDim) : null;
            return new ScorePlanResult
            {
                Outputs = outputs,
                Abc = abc,
                Truncated = truncated,
                ScoreTokens = ids.Length,
                PrefixTokens = budget.PrefixTokens,
                BudgetTokens = budget.BudgetTokens,
                BudgetSeconds = budget.BudgetSeconds,
            };
        }

        ScorePlanResult Budget(MusicRequest request)
        {
            Yue2Request yue2 = Yue2RequestMapping.Build(request);
            Yue2Budget budget = pipeline.BudgetFor(yue2);
            return new ScorePlanResult
            {
                Abc = yue2.Abc,
                ScoreTokens = budget.ScoreTokens,
                PrefixTokens = budget.PrefixTokens,
                BudgetTokens = budget.BudgetTokens,
                BudgetSeconds = budget.BudgetSeconds,
            };
        }

        return new MusicRunner(config.SampleRate, Synth, pipeline, decoders, held)
        {
            Identity = identity ?? new CheckpointIdentity("in-memory", 0, string.Empty),
            Planner = Plan,
            Budgeter = Budget,
        };
    }

    /// <summary>The conventional user-placed location, <c>{models}/audio/music/yue2/*.safetensors</c> or <c>*.gguf</c>.</summary>
    /// <remarks><para>A caller who named a variant gets that variant's own filename or nothing — serving whatever else
    /// happens to be in the directory would hand them a different precision than they asked for, under that variant's
    /// cache key. Only the default resolution takes what is placed, in sorted order: enumeration order is the
    /// filesystem's, and picking a different checkpoint run to run is indistinguishable from the model drifting.</para>
    /// <para>There a GGUF naming the precision <paramref name="quant"/> resolved to wins, which is how
    /// <see cref="AudioLmQuant"/> selects one. Nothing is quantized at load and nothing here downloads a GGUF — the hub
    /// ships none, so placing the file is the only way one arrives.</para></remarks>
    private static string? LocatePlaced(string file, AudioLmQuant quant)
    {
        string directory = AudioModelRoot.WeightsDirectory(Category, "yue2");
        if (!Directory.Exists(directory)) return null;
        List<string> candidates = [.. Directory.EnumerateFiles(directory, "*", SearchOption.TopDirectoryOnly)
            .Where(f => f.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
                || f.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f, StringComparer.Ordinal)];
        string preferred = Path.GetFileName(file);
        string? exact = candidates.FirstOrDefault(f => Path.GetFileName(f).Equals(preferred, StringComparison.OrdinalIgnoreCase));
        if (!string.Equals(file, Bf16File, StringComparison.Ordinal))
            return exact;

        string? quantTag = quant switch
        {
            AudioLmQuant.Q4K => "q4_k",
            AudioLmQuant.Q8 => "q8_0",
            _ => null,
        };
        string? gguf = quantTag is null ? null
            : candidates.FirstOrDefault(f => f.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                && Path.GetFileName(f).Contains(quantTag, StringComparison.OrdinalIgnoreCase));
        return gguf ?? exact ?? candidates.FirstOrDefault(f => f.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase));
    }
}
