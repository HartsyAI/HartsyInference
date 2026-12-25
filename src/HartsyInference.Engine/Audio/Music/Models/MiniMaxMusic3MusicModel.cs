using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Frontends;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>MiniMax Music 3 — lyrics- and caption-conditioned song generation up to six minutes, 44.1 kHz stereo.
/// An 8B Qwen3 emits one semantic RVQ code per 25 Hz frame while a 0.6B depth decoder fills in the seven residual
/// codebooks; the two models' hidden states (not their discrete codes) condition a flow-matching transformer whose
/// latents a DAC-style vocoder turns into audio.
///
/// <para>Only the diffusers-format subfolders are fetched. The repo also carries the SGLang-native format
/// (<c>qwen_7B/</c>, <c>flowmatching_vae.pth</c>, <c>dav.pth</c>) — another 28 GB the engine never reads.</para>
///
/// <para>The two stages never need to be resident together, so the language model's weights are freed before the
/// flow stage is preloaded. That is what lets the quantized variants run on a 12 GB card.</para></summary>
internal static class MiniMaxMusic3MusicModel
{
    private const string DefaultRepo = "MiniMaxAI/MiniMax-Music3";
    private const string Category = "music";

    // Longest suffix first, so "q4_0" is not read as "q4".
    private static readonly (string Suffix, string Mode)[] QuantSuffixes =
    [
        ("q8_0", "q8_0"), ("q8", "q8_0"), ("q6_k", "q6_k"), ("q6", "q6_k"), ("q5_k", "q5_k"), ("q5", "q5_k"),
        ("q4_k", "q4_k"), ("q4_0", "q4_0"), ("q4", "q4_k"),
    ];

    /// <summary>Relative cost of each stage; estimates, not measurements.</summary>
    private static readonly (string Name, double Weight)[] Weights =
        [(MusicStageNames.Tokens, 60), (MusicStageNames.Flow, 30), (MusicStageNames.Decode, 10)];

    /// <summary>A user-selected checkpoint (<see cref="AudioModelSelector.LocalPath"/>: any layout <see cref="MiniMaxMusic3FlowCheckpoint"/> reads) is honored for the flow transformer, and for the condition encoder when the file carries it — it participates in the cache key so switching checkpoints never serves the previous file's runner. The other weights come from the selected repository.</summary>
    internal static MusicModelDescriptor Descriptor { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        SupportsLayerSharding = true,
        ResolveFiles = ResolveFilesAsync,
        CacheKey = selector =>
            $"{ResolveRepo(selector.Variant)}|{ResolveQuant(selector.Variant) ?? "bf16"}|{selector.LocalPath ?? ""}",
        LoadAsync = (context, selector, cancel) =>
            LoadAsync(context, ResolveRepo(selector.Variant), ResolveQuant(selector.Variant), selector.LocalPath, cancel),
        Stages = _ => Weights,
    };

    /// <summary>A bare id is the released checkpoint; an <c>org/repo</c> variant passes through so a future official release needs no code change. The precision suffix does not affect repo selection.</summary>
    private static string ResolveRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        return id.Contains('/', StringComparison.Ordinal) ? id.Split(':')[0] : DefaultRepo;
    }

    /// <summary>Maps a variant's precision suffix to a quant mode for the global language model: <c>-q8</c>/<c>:q8</c> → q8_0, <c>q6</c> → q6_k, <c>q5</c> → q5_k, <c>q4</c> → q4_k (<c>q4_0</c> stays q4_0), else null (the checkpoint's BF16).</summary>
    internal static string? ResolveQuant(string variant)
    {
        string lower = (variant ?? string.Empty).Trim().ToLowerInvariant();
        foreach ((string suffix, string mode) in QuantSuffixes)
        {
            if (lower.EndsWith(suffix, StringComparison.Ordinal))
            {
                return mode;
            }
        }
        return null;
    }

    private const string TokenizerFile = "tokenizer/tokenizer.json";

    /// <summary>Custom checkpoints can use a different vocabulary and must supply their tokenizer.</summary>
    internal static bool UsesEmbeddedTokenizer(string repo) =>
        repo == DefaultRepo && EmbeddedTokenizerResources.HasQwen3TokenizerJson;

    /// <summary>Only the components the runner opens. Each carries its own repo because the runtime cache key
    /// includes the quantization and selected path. Keep the flow transformer last for installation.</summary>
    private static async Task<IReadOnlyList<AudioModelFile>> ResolveFilesAsync(AudioModelSelector selector, CancellationToken cancel)
    {
        if (File.Exists(selector.LocalPath) || Directory.Exists(selector.LocalPath))
        {
            // A local flow file may already include the condition encoder. Never fetch a second flow checkpoint.
            return [];
        }
        string repo = ResolveRepo(selector.Variant);
        List<AudioModelFile> files = [];
        if (!UsesEmbeddedTokenizer(repo))
        {
            files.Add(new AudioModelFile(TokenizerFile, Repo: repo));
        }
        foreach (string component in new[] { "language_model", "rvq_depth_decoder", "condition_encoder", "vocoder", "transformer" })
        {
            files.AddRange(await AudioCheckpoints.ResolveSubfolderFilesAsync(repo, component, Category, cancel).ConfigureAwait(false));
        }
        return files;
    }

    private static async Task<IMusicRunner> LoadAsync(MusicLoadContext context, string repo, string? quant, string? localPath, CancellationToken cancel)
    {
        GgufTokenizer tokenizer;
        if (UsesEmbeddedTokenizer(repo))
        {
            tokenizer = HfTokenizerJson.LoadMiniMaxMusic3();
        }
        else
        {
            string path = await AudioModelCache.GetAsync(repo, TokenizerFile, Category, ct: cancel).ConfigureAwait(false);
            using FileStream json = File.OpenRead(path);
            tokenizer = HfTokenizerJson.LoadByteLevelBpe(json);
        }
        (IReadOnlyDictionary<string, Tensor> languageWeights, IDisposable[] languageLoaders) =
            await AudioCheckpoints.LoadSubfolderAsync(repo, "language_model", Category, cancel).ConfigureAwait(false);
        (IReadOnlyDictionary<string, Tensor> depthWeights, IDisposable[] depthLoaders) =
            await AudioCheckpoints.LoadSubfolderAsync(repo, "rvq_depth_decoder", Category, cancel).ConfigureAwait(false);

        // A user-selected checkpoint carries the flow DiT (and sometimes the condition encoder); a file that is
        // neither is refused loudly rather than silently generating with substituted weights.
        IReadOnlyDictionary<string, Tensor> conditionWeights;
        IReadOnlyDictionary<string, Tensor> ditWeights;
        IDisposable[] conditionLoaders = [];
        IDisposable[] ditLoaders;
        if (!string.IsNullOrEmpty(localPath) && (File.Exists(localPath) || Directory.Exists(localPath)))
        {
            MiniMaxMusic3FlowWeights flowFile = MiniMaxMusic3FlowCheckpoint.Open(localPath);
            ditWeights = flowFile.Transformer;
            ditLoaders = [flowFile];
            if (flowFile.ConditionEncoder is { } selectedCondition)
            {
                conditionWeights = selectedCondition;
            }
            else
            {
                try
                {
                    (conditionWeights, conditionLoaders) =
                        await AudioCheckpoints.LoadSubfolderAsync(repo, "condition_encoder", Category, cancel).ConfigureAwait(false);
                }
                catch
                {
                    // The selected file stays mapped until the runner owns it; a failed repo fetch must not strand it.
                    flowFile.Dispose();
                    throw;
                }
            }
            Logs.Info($"[Audio][MiniMaxMusic3] Flow DiT from selected checkpoint '{Path.GetFileName(localPath)}' ({flowFile.Layout}); "
                + $"{(flowFile.ConditionEncoder is null ? "condition encoder, " : "")}language model, depth decoder, vocoder from {repo}.");
        }
        else
        {
            (conditionWeights, conditionLoaders) =
                await AudioCheckpoints.LoadSubfolderAsync(repo, "condition_encoder", Category, cancel).ConfigureAwait(false);
            (ditWeights, ditLoaders) =
                await AudioCheckpoints.LoadSubfolderAsync(repo, "transformer", Category, cancel).ConfigureAwait(false);
        }
        (IReadOnlyDictionary<string, Tensor> vocoderWeights, IDisposable[] vocoderLoaders) =
            await AudioCheckpoints.LoadSubfolderAsync(repo, "vocoder", Category, cancel).ConfigureAwait(false);

        IReadOnlyDictionary<string, Tensor> preparedLanguage =
            MiniMaxMusic3WeightPolicy.PrepareLanguageModel(languageWeights, repo, quant, out IDisposable? quantCache);
        // numerics.mm3DepthQuant=false leaves the depth decoder at checkpoint precision, so its share of the
        // autoregressive stage can be measured independently of the language model's.
        string? depthQuant = EngineKnobs.Mm3DepthQuant.Value ? quant : null;
        IReadOnlyDictionary<string, Tensor> preparedDepth =
            MiniMaxMusic3WeightPolicy.PrepareDepthDecoder(depthWeights, repo, depthQuant, out IDisposable? depthQuantCache);
        IReadOnlyDictionary<string, Tensor> preparedDit =
            MiniMaxMusic3WeightPolicy.PrepareTransformer(ditWeights, repo, quant, out IDisposable? ditCast);
        // Copies first, so the checkpoint dictionaries are not patched. As before, every Transformer layer is tried on the flow transformer and on the language model.
        Dictionary<string, Tensor> languageCopy = new(preparedLanguage, StringComparer.Ordinal);
        Dictionary<string, Tensor> ditCopy = new(preparedDit, StringComparer.Ordinal);
        ModelAssets.Lora.LoraStack? loras = MusicLoras.Merge(context, "MiniMaxMusic3", null, ditCopy, [languageCopy]);
        preparedLanguage = languageCopy;
        preparedDit = ditCopy;

        // The quantized variants are the small-card path, where an F32 KV cache is the difference between
        // a five-minute song fitting and not.
        MiniMaxMusic3GlobalLm languageModel = new MiniMaxMusic3GlobalLm(halfPrecisionKv: quant is not null && context.Backend.SupportsF16KvCache);
        languageModel.LoadWeights(preparedLanguage);
        MiniMaxMusic3DepthDecoder depthDecoder = new MiniMaxMusic3DepthDecoder();
        depthDecoder.LoadWeights(preparedDepth);
        MiniMaxMusic3ConditionEncoder conditionEncoder = new MiniMaxMusic3ConditionEncoder();
        conditionEncoder.LoadWeights(conditionWeights);
        MiniMaxMusic3Dit dit = new MiniMaxMusic3Dit();
        dit.LoadWeights(preparedDit);
        MiniMaxMusic3Vocoder vocoder = new MiniMaxMusic3Vocoder();
        vocoder.LoadWeights(vocoderWeights);

        MiniMaxMusic3ArPipeline autoregressive = new MiniMaxMusic3ArPipeline(languageModel, depthDecoder);
        MiniMaxMusic3FlowPipeline flow = new MiniMaxMusic3FlowPipeline(context.Backend, conditionEncoder, dit);
        Logs.Info($"[Audio][MiniMaxMusic3] Loaded {repo} ({(quant is null ? "bf16" : quant)} language model, "
            + $"{vocoder.SampleRate} Hz stereo).");

        MusicAudio Synth(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            // ACE-Step's mapping, which the CLI and the request DTO already speak: the style/description rides in
            // Genre and the lyrics in Prompt.
            string caption = string.IsNullOrWhiteSpace(request.Genre) ? "A warm instrumental track." : request.Genre;
            string lyrics = LyricsOf(request);
            (int[] conditional, int[] unconditional) = MiniMaxMusic3Prompt.Tokenize(tokenizer, caption, lyrics);

            int frames = (int)Math.Clamp(
                Math.Round(request.Duration.Filled() * MiniMaxMusic3ArPipeline.FrameRate), 1, MiniMaxMusic3ArPipeline.MaxAudioFrames);
            int steps = request.InferSteps.Filled();
            float cfgScale = (float)request.CfgScale.Filled();

            if (context.IsSharded)
            {
                int cacheLength = conditional.Length + frames + 2;
                languageModel.Placement = BuildLanguagePlacement(context, languageModel, depthDecoder,
                    conditionEncoder, dit, vocoder, cacheLength, quant is not null);
                VerifySplitMemory(languageModel.Placement, backend, languageModel, depthDecoder, conditionEncoder, dit,
                    vocoder, cacheLength, quant is not null);
            }

            long autoregressiveStart = Environment.TickCount64;
            float[] frameHiddens;
            int produced;
            // Preloads INSIDE the guarded region: an OOM mid-preload otherwise leaks every already-uploaded
            // batch (the finally would never run), leaving the card full for all later generations.
            try
            {
                if (languageModel.Placement is { } placement)
                {
                    foreach (LlmStage stage in placement.Stages)
                    {
                        stage.Backend.PreloadWeights(languageModel.EnumerateStageWeights(stage, includeRedundantSplits: quant is not null));
                    }
                    backend.PreloadWeights(languageModel.EnumerateHeadWeights());
                }
                else
                {
                    backend.PreloadWeights(languageModel.EnumerateWeights());
                }
                backend.PreloadWeights(depthDecoder.EnumerateWeights());
                (frameHiddens, produced) = autoregressive.Generate(backend, conditional, unconditional, frames,
                    request.Seed ?? 0,
                    progress is null ? null : (done, total) => progress.Report(MusicStageNames.Tokens, done, total), ct);
            }
            finally
            {
                backend.Sync();
                if (languageModel.Placement is { } placement)
                {
                    foreach (LlmStage stage in placement.Stages)
                    {
                        stage.Backend.Sync();
                        stage.Backend.FreeWeights(languageModel.EnumerateStageWeights(stage));
                        if (!ReferenceEquals(stage.Backend, backend))
                        {
                            stage.Backend.FreeActivations();
                            stage.Backend.TrimMemoryPool();
                        }
                    }
                    backend.FreeWeights(languageModel.EnumerateHeadWeights());
                }
                else
                {
                    backend.FreeWeights(languageModel.EnumerateWeights());
                }
                backend.FreeWeights(depthDecoder.EnumerateWeights());
            }
            long autoregressiveMs = Environment.TickCount64 - autoregressiveStart;
            Logs.Info($"[Audio][MiniMaxMusic3] Autoregressive stage produced {produced} frames "
                + $"({produced / MiniMaxMusic3ArPipeline.FrameRate:0.0}s of audio) in {autoregressiveMs / 1000.0:0.0}s "
                + $"({autoregressiveMs / (double)Math.Max(1, produced):0.0} ms/frame); flow-matching {steps} steps per window.");
            long flowStart = Environment.TickCount64;

            Tensor[] chunks;
            try
            {
                backend.PreloadWeights(conditionEncoder.EnumerateWeights());
                backend.PreloadWeights(dit.EnumerateWeights());
                chunks = flow.Denoise(frameHiddens, produced, steps, cfgScale, request.Seed ?? 0,
                    progress is null ? null : (done, total) => progress.Report(MusicStageNames.Flow, done, total), ct);
            }
            finally
            {
                backend.Sync();
                backend.FreeWeights(dit.EnumerateWeights());
                backend.FreeWeights(conditionEncoder.EnumerateWeights());
            }

            long flowMs = Environment.TickCount64 - flowStart;
            long vocodeStart = Environment.TickCount64;
            Tensor[] waveforms = new Tensor[chunks.Length];
            try
            {
                backend.PreloadWeights(vocoder.EnumerateWeights());
                for (int i = 0; i < chunks.Length; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    waveforms[i] = vocoder.Decode(backend, chunks[i]);
                    progress?.Report(MusicStageNames.Decode, i + 1, chunks.Length);
                }
                (float[] left, float[] right) = MiniMaxMusic3FlowPipeline.Stitch(waveforms, MiniMaxMusic3Vocoder.LatentHopLength);
                Logs.Info($"[Audio][MiniMaxMusic3] Stage timing — autoregressive {autoregressiveMs / 1000.0:0.0}s, "
                    + $"flow {flowMs / 1000.0:0.0}s over {chunks.Length} window(s), "
                    + $"vocoder {(Environment.TickCount64 - vocodeStart) / 1000.0:0.0}s.");
                return MusicAudio.Stereo(left, right);
            }
            finally
            {
                foreach (Tensor waveform in waveforms)
                {
                    waveform?.Dispose();
                }
                foreach (Tensor chunk in chunks)
                {
                    chunk.Dispose();
                }
                backend.Sync();
                backend.FreeWeights(vocoder.EnumerateWeights());
            }
        }

        IDisposable?[] keep =
        [
            autoregressive, flow, languageModel, depthDecoder, conditionEncoder, dit, vocoder, quantCache, depthQuantCache, ditCast, loras,
            .. languageLoaders, .. depthLoaders, .. conditionLoaders, .. ditLoaders, .. vocoderLoaders,
        ];
        return new MusicRunner(vocoder.SampleRate, Synth, keep);
    }

    /// <summary>Plans the decoder's contiguous stages using the engine's configured devices and ratios.</summary>
    private static LlmPlacement BuildLanguagePlacement(MusicLoadContext context, MiniMaxMusic3GlobalLm model,
        MiniMaxMusic3DepthDecoder depth, MiniMaxMusic3ConditionEncoder condition, MiniMaxMusic3Dit dit,
        MiniMaxMusic3Vocoder vocoder, int cacheLength, bool quantized)
    {
        long totalBytes = model.EnumerateWeights().Sum(tensor => Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
        string[] devices = [.. context.ShardStages!.Select(stage => stage.Selector)];
        IReadOnlyList<LlmStagePlan> plan = PlacementPlanner.LlmSplitPlan(
            devices, context.ShardRatios, model.NumLayers, totalBytes / model.NumLayers);
        List<LlmStage> stages = new(plan.Count);
        foreach (LlmStagePlan stage in plan)
        {
            IBackend backend = context.ShardStages!.First(item => item.Selector == stage.Device).Backend;
            stages.Add(new LlmStage(backend, stage.StartLayer, stage.EndLayer));
        }
        // The shared planner divides by available VRAM, but this pipeline also keeps the head and depth model
        // on the primary. For automatic two-card placement, find the nearest cut that actually passes the
        // same per-stage budget check used at admission. An explicit ratio is never silently overridden.
        if (stages.Count == 2 && context.ShardRatios is null)
        {
            int preferred = stages[0].EndLayer;
            int cut = SelectFeasibleCut(model.NumLayers, preferred, candidate =>
            {
                LlmPlacement trial = new([new LlmStage(stages[0].Backend, 0, candidate),
                    new LlmStage(stages[1].Backend, candidate, model.NumLayers)]);
                try
                {
                    VerifySplitMemory(trial, context.Backend, model, depth, condition, dit, vocoder, cacheLength, quantized);
                    return true;
                }
                catch (OutOfVramException)
                {
                    return false;
                }
            });
            if (cut > 0)
            {
                stages[0] = new LlmStage(stages[0].Backend, 0, cut);
                stages[1] = new LlmStage(stages[1].Backend, cut, model.NumLayers);
            }
        }
        Logs.Info("[Audio][MiniMaxMusic3] Language model layer split: "
            + string.Join(" + ", stages.Select((stage, i) => $"{plan[i].Device}[{stage.StartLayer},{stage.EndLayer})")) + ".");
        return new LlmPlacement(stages);
    }

    /// <summary>Finds the valid interior boundary closest to the shared planner's preferred cut.</summary>
    internal static int SelectFeasibleCut(int layerCount, int preferred, Func<int, bool> fits)
    {
        for (int distance = 0; distance < layerCount; distance++)
        {
            int lower = preferred - distance;
            if (lower > 0 && lower < layerCount && fits(lower)) return lower;
            int upper = preferred + distance;
            if (distance > 0 && upper > 0 && upper < layerCount && fits(upper)) return upper;
        }
        return -1;
    }

    /// <summary>Checks every participating device before uploading the split decoder. The estimate includes both
    /// guidance caches, the primary's semantic head and depth decoder, and the shared decoder's device headroom.</summary>
    private static void VerifySplitMemory(LlmPlacement placement, IBackend primary, MiniMaxMusic3GlobalLm model,
        MiniMaxMusic3DepthDecoder depth, MiniMaxMusic3ConditionEncoder condition, MiniMaxMusic3Dit dit,
        MiniMaxMusic3Vocoder vocoder, int cacheLength, bool quantized)
    {
        Dictionary<IBackend, long> needed = new(ReferenceEqualityComparer.Instance);
        foreach (LlmStage stage in placement.Stages)
        {
            long weights = model.EnumerateStageWeights(stage, includeRedundantSplits: quantized)
                .Sum(tensor => Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
            // Two branches, keys and values, eight KV heads of width 128. F16 is used only when supported.
            int elementBytes = quantized && primary.SupportsF16KvCache ? 2 : 4;
            long kv = (long)(stage.EndLayer - stage.StartLayer) * cacheLength * 2 * 2 * 8 * 128 * elementBytes;
            needed.TryGetValue(stage.Backend, out long prior);
            needed[stage.Backend] = checked(prior + weights + kv);
        }
        needed.TryGetValue(primary, out long primaryStage);
        long heads = model.EnumerateHeadWeights().Concat(depth.EnumerateWeights())
            .Sum(tensor => Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
        long flow = condition.EnumerateWeights().Concat(dit.EnumerateWeights())
            .Sum(tensor => Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
        long decode = vocoder.EnumerateWeights().Sum(tensor => Tensor.ComputeByteSize(tensor.Shape, tensor.DType));
        needed[primary] = Math.Max(primaryStage + heads, Math.Max(flow, decode));
        foreach ((IBackend device, long bytes) in needed)
        {
            (long free, long total) = device.GetVramInfo();
            VerifyDeviceBudget(free, total, bytes, device.Capabilities.Name);
        }
    }

    /// <summary>Refuses unknown or insufficient memory for the split before any device weights are uploaded.</summary>
    internal static void VerifyDeviceBudget(long free, long total, long bytes, string deviceName)
    {
        long budget = LlmPlacement.DeviceBudget(free, total, allWeights: true);
        // Account for cache allocator rounding and transient conversions as well as the four-GiB runtime reserve.
        long estimate = checked(bytes + bytes / 4);
        if (total <= 0 || free <= 0 || estimate > budget)
        {
            throw new OutOfVramException($"MiniMax Music 3 cannot verify enough memory for its split on {deviceName}: "
                + $"estimated {estimate >> 20} MiB plus runtime headroom, {free >> 20} MiB free. "
                + "Wait for GPU memory or choose a smaller variant.");
        }
    }

    /// <summary>The lyrics the model is sent: the caller's, or the model's own instrumental tag when the song is to have none (an empty prompt, or <c>Instrumental</c>).</summary>
    internal static string LyricsOf(MusicRequest request)
        => request.Instrumental || string.IsNullOrWhiteSpace(request.Prompt) ? "[instrumental]" : request.Prompt;
}
