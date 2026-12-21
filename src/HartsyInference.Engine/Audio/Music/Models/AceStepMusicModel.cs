using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Frontends;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Music;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>ACE-Step 1.5 — a flow-matching music DiT over 25 Hz Oobleck latents → 48 kHz stereo. The DiT variant is a registered checkpoint that self-heals by download when missing; the Oobleck VAE and the Qwen3-Embedding condition encoder come from the Comfy-Org distribution. Optionally driven by the 5 Hz LM planner.</summary>
internal static class AceStepMusicModel
{
    private const int QwenEosId = 151643;   // Qwen3-Embedding <|endoftext|>
    private const string AceStep15Repo = "Comfy-Org/ace_step_1.5_ComfyUI_files";
    private const string AceStep15VaeFile = "split_files/vae/ace_1.5_vae.safetensors";
    private const string AceStep15TurboFile = "split_files/diffusion_models/acestep_v1.5_turbo.safetensors";
    private const string QwenEmbeddingRepo = "Qwen/Qwen3-Embedding-0.6B";
    private const string QwenEmbeddingFile = "model.safetensors";

    /// <summary>The longest 1.5 render, read from the recipe so the loader and the request check share one number.</summary>
    private static double MaxSeconds => MusicRecipeRegistry.MaxDurationSeconds(AudioWeightsCatalog.AceStepId);

    internal static MusicModelDescriptor Descriptor { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = false,
        CacheKey = selector => MusicCatalog.ResolveLocalCheckpoint(AudioWeightsCatalog.AceStepId, selector),
        LoadAsync = LoadAsync,
        Stages = Stages,
    };

    /// <summary>Reads the checkpoint header alone: whether it is the v1 all-in-one, and the model id the converter stamped into it. The loader and the recipe share this one sniff.</summary>
    internal static (bool IsV1, string? StampedModelId) SniffHeader(string path)
    {
        using SafeTensorsLoader sniff = new SafeTensorsLoader();
        sniff.Load(path);
        return (AceStepCheckpointConverter.IsV1AllInOne(sniff.Descriptors), sniff.Metadata?.GetValueOrDefault("hartsy.model_id"));
    }

    /// <summary>The 5 Hz planner runs only on 1.5, when a planner is selected; the sampler always runs.</summary>
    private static IReadOnlyList<(string Name, double Weight)> Stages(MusicRequest request)
        => MusicRequestValidator.PlannerSelected(request.LmModel)
            ? [(MusicStageNames.Score, 30), (MusicStageNames.Denoise, 65), (MusicStageNames.Decode, 5)]
            : [(MusicStageNames.Denoise, 95), (MusicStageNames.Decode, 5)];

    private static async Task<IMusicRunner> LoadAsync(MusicLoadContext context, AudioModelSelector selector, CancellationToken cancel)
    {
        string variant = (selector.Variant ?? string.Empty).Trim();
        string localPath = MusicCatalog.ResolveLocalCheckpoint(AudioWeightsCatalog.AceStepId, selector);
        // Migration: the legacy Comfy-Org filename is byte-identical to the official bundle turbo (same upstream LFS
        // sha256) — rename instead of re-downloading 4.8 GB.
        if (!File.Exists(localPath) && variant.Equals("turbo", StringComparison.OrdinalIgnoreCase))
        {
            string legacy = Path.Combine(Path.GetDirectoryName(localPath)!, "acestep_v1.5_turbo.safetensors");
            if (File.Exists(legacy))
            {
                Logs.Info($"[Audio][ACE-Step] Migrating legacy turbo checkpoint filename → '{Path.GetFileName(localPath)}'.");
                File.Move(legacy, localPath);
            }
        }
        string mainPath;
        if (File.Exists(localPath))
        {
            mainPath = localPath;
        }
        else if (AudioWeightsCatalog.AssetsFor(AudioWeightsCatalog.AceStepId, variant).Count > 0)
        {
            Logs.Info($"[Audio][ACE-Step] '{variant}' weights missing — downloading this variant's file set.");
            await AudioWeightsCatalog.EnsureAsync(AudioWeightsCatalog.AceStepId, variant, cancel).ConfigureAwait(false);
            mainPath = localPath;
        }
        else
        {
            mainPath = await AudioModelCache.GetAsync(AceStep15Repo, AceStep15TurboFile, category: "music", ct: cancel).ConfigureAwait(false);
        }
        // v1 all-in-one (Comfy repackage) routes to its own arm — BEFORE the 1.5 companion downloads.
        {
            (bool isV1, string? stamped) = SniffHeader(mainPath);
            // A path-selected checkpoint may carry no variant (or the family id in its place); fall back to the stamped model id.
            if (AudioWeightsCatalog.AssetsFor(AudioWeightsCatalog.AceStepId, variant).Count == 0 && stamped is { Length: > 0 })
            {
                variant = stamped;
            }
            if (isV1)
            {
                return await LoadV1Async(context, mainPath, cancel).ConfigureAwait(false);
            }
        }

        string vaePath = await AudioModelCache.GetAsync(AceStep15Repo, AceStep15VaeFile, category: "music", ct: cancel).ConfigureAwait(false);
        string qwenPath = await AudioModelCache.GetAsync(QwenEmbeddingRepo, QwenEmbeddingFile, category: "music", ct: cancel).ConfigureAwait(false);

        // The sidecar config.json (downloaded with the variant) drives dims + is_turbo; absent = 2B turbo defaults.
        string sidecarConfig = Path.ChangeExtension(mainPath, null) + ".config.json";
        if (!File.Exists(sidecarConfig)
            && AudioWeightsCatalog.AssetsFor(AudioWeightsCatalog.AceStepId, variant).FirstOrDefault(a => a.Role == "config") is { } configAsset)
        {
            // Not beside the checkpoint (a renamed or converted file): fall back to the variant's own config.
            sidecarConfig = await ModelDownloader.EnsureSideModelAsync(configAsset, downloadIfMissing: true, null, cancel).ConfigureAwait(false);
        }
        AceStep15Config config = File.Exists(sidecarConfig)
            ? AceStep15Config.FromJson(await File.ReadAllTextAsync(sidecarConfig, cancel).ConfigureAwait(false))
            : new AceStep15Config();
        // Keep bf16 residency (upstream's inference dtype; ~half the host RAM + PCIe streaming — XL would not fit as
        // F32). Host-read tensors are cast to F32 selectively inside the models.
        using LoadScope scope = new();
        (Dictionary<string, Tensor> weights, SafeTensorsLoader mainLoader) = AceStepCheckpointConverter.LoadModel15(mainPath, castToF32: false);
        scope.Add(mainLoader);
        AceStep15Dit dit = new AceStep15Dit(config);
        dit.LoadWeights(weights);
        // The condition side runs at encoder width (XL: 2048 under a 2560 decoder; identity for 2B).
        AceStep15ConditionEncoder conditionEncoder = new AceStep15ConditionEncoder(config.EncoderVariant());
        conditionEncoder.LoadWeights(weights);

        SafeTensorsLoader vaeLoader = scope.Add(new SafeTensorsLoader());
        vaeLoader.Load(vaePath);
        OobleckVae vae = scope.Add(new OobleckVae(OobleckConfig.AceStep15));
        vae.LoadWeights(vaeLoader.GetAllTensors());

        SafeTensorsLoader qwenLoader = scope.Add(new SafeTensorsLoader());
        qwenLoader.Load(qwenPath);
        LlamaStyleEncoder qwen = scope.Add(new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_Embedding_0_6B));
        qwen.LoadWeights(qwenLoader.GetAllTensors());
        Qwen3Tokenizer tokenizer = scope.Add(new Qwen3Tokenizer());

        AceStepPipeline15 pipeline = scope.Add(new AceStepPipeline15(context.Backend, dit, conditionEncoder, vae, config));
        // Beside the checkpoint first; a checkpoint selected by path elsewhere uses the catalog's shared copy.
        string latentDirectory = Path.GetDirectoryName(mainPath)!;
        // The latent is optional (absent = VAE recompute), so only a copy already on disk is used; nothing is fetched.
        if (!File.Exists(Path.Combine(latentDirectory, "acestep-v15-silence_latent.pt"))
            && AudioWeightsCatalog.AssetsFor(AudioWeightsCatalog.AceStepId, variant).FirstOrDefault(a => a.Role == "silence-latent") is { } latentAsset
            && File.Exists(ModelDownloader.TargetPath(latentAsset)))
        {
            latentDirectory = Path.GetDirectoryName(ModelDownloader.TargetPath(latentAsset))!;
        }
        LoadSilenceLatent(pipeline, latentDirectory);
        // 5 Hz code detokenizer (LM-planner hints → 25 Hz latents); its weights ride in the same checkpoint.
        AceStep15AudioDetokenizer detokenizer = scope.Add(new AceStep15AudioDetokenizer(config));
        detokenizer.LoadWeights(weights);
        PlannerHolder plannerHolder = scope.Add(new PlannerHolder());
        // The learned CFG uncond row ships in every checkpoint; base/sft need it (turbo keeps CFG off).
        if (weights.TryGetValue("null_condition_emb", out Tensor? nullEmb))
        {
            pipeline.SetNullConditionEmb(CopyToF32(nullEmb));
        }
        MusicDefaults variantDefaults = new AceStepMusicRecipe().DefaultsFor(variant);
        Logs.Info($"[Audio][ACE-Step] Loaded 1.5 '{variant}' ({(config.IsTurbo ? "turbo" : "CFG")}, 48 kHz stereo, "
            + $"default {variantDefaults.Steps} steps, shift {variantDefaults.Shift}).");

        // <|endoftext|> is a special token: tokenize the surrounding text separately and splice the id in. The
        // Qwen3-Embedding post-processor then appends one more <|endoftext|>, which is replicated here.
        int[] TokenizeWithEos(string body, string tail = "")
        {
            int[] raw = AudioTextFrontend.Qwen3Ids(body ?? string.Empty);
            int[] tailIds = tail.Length == 0 ? [] : AudioTextFrontend.Qwen3Ids(tail);
            int[] tokens = new int[raw.Length + 1 + tailIds.Length + 1];
            raw.CopyTo(tokens, 0);
            tokens[raw.Length] = QwenEosId;
            tailIds.CopyTo(tokens, raw.Length + 1);
            tokens[^1] = QwenEosId;
            return tokens;
        }

        // Text/caption branch: a full Qwen3-Embedding forward → last_hidden_state (upstream infer_text_embeddings).
        Tensor EncodeQwenText(IBackend device, int[] tokens)
        {
            Tensor batch = qwen.Encode(device, [tokens]);
            Tensor sliced = CfgHelper.SliceBatchElement(batch, 0, tokens.Length, config.TextHiddenDim);
            batch.Dispose();
            return sliced;
        }

        // Lyric branch: embedding-table lookup ONLY — upstream infer_lyric_embeddings uses embed_tokens, not a forward.
        Tensor EmbedQwenLyrics(int[] tokens)
        {
            Tensor batch = qwen.LookupEmbeddings(tokens);
            Tensor sliced = CfgHelper.SliceBatchElement(batch, 0, tokens.Length, config.TextHiddenDim);
            batch.Dispose();
            return sliced;
        }

        MusicAudio Synth(IBackend device, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            // A placed checkpoint reaches here without the variant's steps, shift and guidance: they are the 1.5 values.
            request = variantDefaults.Apply(request);
            if (request.UseErgTag is not null || request.UseErgLyric is not null || request.UseErgDiffusion is not null)
            {
                throw new NotSupportedException(
                    "The ERG toggles are ACE-Step v1 only — 1.5's guidance stack has no ERG stage. Unset them or pick a v1 checkpoint.");
            }
            EditInputs? edit = ResolveEdit(request, config);
            // Continuation re-generates the source AND the appended tail in one pass, so the DiT duration is the sum;
            // repaint/cover run at the source's own length and ignore the requested duration.
            double duration = edit is null ? Math.Clamp(request.Duration.Filled(), 1d, MaxSeconds) : edit.TotalSeconds;
            // Upstream SFT_GEN_PROMPT layout: the DiT is trained on THIS format — a bare style string is
            // out-of-distribution.
            string caption = string.IsNullOrWhiteSpace(request.Genre) ? "pop" : request.Genre;
            string metas =
                $"- bpm: {request.Bpm?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "N/A"}\n"
                + $"- timesignature: {(string.IsNullOrWhiteSpace(request.TimeSignature) ? "N/A" : request.TimeSignature)}\n"
                + $"- keyscale: {(string.IsNullOrWhiteSpace(request.KeyScale) ? "N/A" : request.KeyScale)}\n"
                + $"- duration: {(int)duration} seconds\n";
            // Upstream swaps the instruction line per task (TASK_INSTRUCTIONS); the DiT is trained on the task-specific
            // wording, and continuation is a masked repaint of the appended tail.
            string instruction = edit?.Mode switch
            {
                "repaint" or "continuation" => "Repaint the mask area based on the given conditions:",
                "cover" => "Generate audio semantic tokens based on the given conditions:",
                _ => "Fill the audio semantic mask based on the given conditions:",
            };
            string textPrompt = $"# Instruction\n{instruction}\n\n# Caption\n{caption}\n\n# Metas\n{metas}";
            Tensor textHidden = EncodeQwenText(device, TokenizeWithEos(textPrompt, tail: "\n"));
            // Upstream _format_lyrics; "[Instrumental]" is the upstream convention for no vocals.
            string language = string.IsNullOrWhiteSpace(request.VocalLanguage) ? "en" : request.VocalLanguage;
            string lyrics = LyricsOf(request);
            Tensor lyricHidden = EmbedQwenLyrics(TokenizeWithEos($"# Languages\n{language}\n\n# Lyric\n{lyrics}"));
            device.Sync();
            device.FreeWeights(qwen.EnumerateWeights());
            try
            {
                // Optional 5 Hz LM planner: caption+lyrics → FSQ codes → detokenized 25 Hz hints.
                Tensor? lmHints = null;
                bool lmThink = false;
                AceStepRequestRules.PlannerWithEdit(request);
                if (MusicRequestValidator.PlannerSelected(request.LmModel))
                {
                    AceStepLmPlanner planner = plannerHolder.GetOrLoad(request.LmModel!.Trim().ToLowerInvariant());
                    lmThink = request.Thinking.Filled();
                    (int[] codes, string _) = planner.Plan(device, caption, lyrics, duration, new AceStepPlannerOptions
                    {
                        Thinking = request.Thinking.Filled(),
                        Temperature = (float)request.LmTemperature.Filled(),
                        CfgScale = (float)request.LmCfgScale.Filled(),
                        TopK = request.LmTopK.Filled(),
                        TopP = (float)request.LmTopP.Filled(),
                        NegativePrompt = request.LmNegativePrompt ?? string.Empty,
                        Seed = request.Seed ?? 0,
                    }, ct,
                        progress is null ? null : (done, total) => progress.Report(MusicStageNames.Score, done, total));
                    device.Sync();
                    device.FreeWeights(planner.EnumerateWeights());
                    Tensor raw = detokenizer.Decode(device, codes);   // [1, codes*5, 64]
                    lmHints = FitHints(raw, config.FrameCount(duration), config.LatentChannels);
                }
                AceStep15GenerateOptions options = new AceStep15GenerateOptions
                {
                    Shift = (float)request.Shift.Filled(),
                    Seed = request.Seed ?? 0,
                    InferSteps = request.InferSteps.Filled(),
                    // The pipeline clamps guidance to 1.0 on turbo configs itself (upstream behavior).
                    GuidanceScale = (float)request.CfgScale.Filled(),
                    GuidanceType = request.GuidanceType ?? string.Empty,
                    CfgIntervalStart = (float)request.CfgIntervalStart.Filled(),
                    CfgIntervalEnd = (float)request.CfgIntervalEnd.Filled(),
                    InferMethod = request.InferMethod ?? string.Empty,
                    // Upstream DCW scalers flip with the LM-think state (dcw_defaults.py).
                    DcwScaler = lmHints is not null && lmThink ? 0.02f : 0.05f,
                    DcwHighScaler = lmHints is not null && lmThink ? 0.06f : 0.02f,
                };
                AceStep15EditPlan? editPlan = edit is null ? null : BuildEditPlan(device, vae, config, edit);
                try
                {
                    (float[] left, float[] right, int _, int _) =
                        pipeline.Generate(textHidden, lyricHidden, duration, options, editPlan,
                        onDecodePart: progress is null ? null : (done, total) => progress.Report(MusicStageNames.Decode, done, total),
                        lmHints: lmHints,
                        onProgress: progress is null ? null : p => progress.Report(MusicStageNames.Denoise, p.Step, p.TotalSteps), cancel: ct);
                    return MusicAudio.Stereo(left, right);
                }
                finally
                {
                    lmHints?.Dispose();
                    editPlan?.SrcLatent.Dispose();
                }
            }
            finally
            {
                textHidden.Dispose();
                lyricHidden.Dispose();
            }
        }

        IMusicRunner runner = new MusicRunner(48_000, Synth, pipeline, vae, detokenizer, plannerHolder, qwen, tokenizer, mainLoader, vaeLoader, qwenLoader);
        scope.Commit();
        return runner;
    }

    /// <summary>Copies a (possibly bf16) tensor into a fresh owned F32 tensor the pipeline can retain.</summary>
    private static unsafe Tensor CopyToF32(Tensor source)
    {
        Tensor copy = new Tensor(source.Shape, DType.F32);
        Tensor f32 = source.DType == DType.F32 ? source : source.CastTo(DType.F32);
        long bytes = f32.Shape.ElementCount * 4;
        Buffer.MemoryCopy((void*)f32.DataPointer, (void*)copy.DataPointer, bytes, bytes);
        if (!ReferenceEquals(f32, source))
        {
            f32.Dispose();
        }
        return copy;
    }

    /// <summary>Crops/pads detokenized hints <c>[1, T, 64]</c> to the pipeline's exact frame count (upstream crops to src length; short hints repeat the final frame).</summary>
    private static unsafe Tensor FitHints(Tensor raw, int frames, int latentChannels)
    {
        int t = (int)raw.Shape[1];
        if (t == frames)
        {
            return raw;
        }
        Tensor fitted = new Tensor(new TensorShape(1, frames, latentChannels), DType.F32);
        float* source = (float*)raw.DataPointer;
        float* destination = (float*)fitted.DataPointer;
        for (int i = 0; i < frames; i++)
        {
            long offset = (long)Math.Min(i, t - 1) * latentChannels;
            Buffer.MemoryCopy(source + offset, destination + (long)i * latentChannels, latentChannels * 4, latentChannels * 4);
        }
        raw.Dispose();
        return fitted;
    }

    /// <summary>Decodes and validates the editing-mode source clip, returning null for plain text-to-music. Only one of continuation/repaint/cover may be set (<see cref="Services.MusicService"/> enforces exclusivity first).</summary>
    private static EditInputs? ResolveEdit(MusicRequest request, AceStep15Config config)
    {
        AudioClip? clip = request.Continuation ?? request.Repaint ?? request.Cover;
        if (clip is null)
        {
            return null;
        }
        string mode = request.Continuation is not null ? "continuation" : request.Repaint is not null ? "repaint" : "cover";
        (float[] left, float[] right) = AudioClipCodec.DecodeStereo(clip, config.SampleRate);
        if (left.Length == 0)
        {
            throw new ArgumentException($"The ACE-Step '{mode}' source clip decoded to no audio.", nameof(request));
        }
        double sourceSeconds = Math.Min(left.Length, right.Length) / (double)config.SampleRate;
        double total = mode == "continuation" ? sourceSeconds + Math.Max(request.Duration.Filled(), 0d) : sourceSeconds;
        if (total < 1d || total > MaxSeconds)
        {
            throw new ArgumentException(
                $"ACE-Step '{mode}' resolves to a {total:0.0}s generation; the pipeline accepts 1..{MaxSeconds:0} s "
                + $"(source is {sourceSeconds:0.0}s).", nameof(request));
        }
        if (mode == "continuation" && request.Duration.Filled() < 1d / config.LatentRate)
        {
            throw new ArgumentException(
                $"ACE-Step 'continuation' needs a Duration of at least one latent frame ({1d / config.LatentRate:0.00}s) to append.", nameof(request));
        }
        if (mode == "repaint")
        {
            AceStepRequestRules.RepaintSpan(request);
            if (request.RepaintStart >= sourceSeconds)
            {
                throw new ArgumentException(
                    $"ACE-Step 'repaint' span starts at {request.RepaintStart:0.00}s, outside the {sourceSeconds:0.0}s source.", nameof(request));
            }
        }
        // Cover strength is the schedule entry point; 0 would emit the source unchanged, so the floor keeps one step.
        float startSigma = mode == "cover" ? (float)Math.Clamp(request.CoverStrength.Filled(), 0.05d, 1d) : 1f;
        return new EditInputs
        {
            Mode = mode,
            Left = left,
            Right = right,
            SourceSeconds = sourceSeconds,
            TotalSeconds = total,
            RepaintStart = request.RepaintStart,
            RepaintEnd = request.RepaintEnd,
            StartSigmaFraction = startSigma,
        };
    }

    /// <summary>Builds the pipeline edit plan for one mode: source latents from the VAE encoder plus the per-frame chunk mask (1 = generate, 0 = preserve) and schedule entry point. <b>Cover is an approximation</b> — upstream feeds FSQ-detokenized 5 Hz hints as <c>src_latents</c> with <c>is_covers=1</c>, and the 25 Hz-latent → 5 Hz-code tokenizer half is not ported here, so raw 25 Hz Oobleck latents are substituted; upstream's cover strength also blends a cover-instruction and a text2music-instruction velocity per step, where this maps it to the schedule entry point instead. Parity-pending on all three modes — none is validated against real weights.</summary>
    private static AceStep15EditPlan BuildEditPlan(IBackend device, OobleckVae vae, AceStep15Config config, EditInputs edit)
    {
        int frames = config.FrameCount(edit.TotalSeconds);
        bool continuation = edit.Mode == "continuation";
        Tensor src = EncodeSourceLatents(device, vae, config, edit, frames, padWithLastFrame: !continuation, out int sourceFrames);
        try
        {
            float[] mask = new float[frames];
            if (continuation)
            {
                if (sourceFrames >= frames)
                {
                    throw new ArgumentException(
                        $"ACE-Step 'continuation' left no frames to generate: the source already fills all {frames} latent frames.");
                }
                for (int i = sourceFrames; i < frames; i++)
                {
                    mask[i] = 1f;
                }
            }
            else if (edit.Mode == "repaint")
            {
                int start = Math.Clamp((int)Math.Floor(edit.RepaintStart * config.LatentRate), 0, frames);
                int end = Math.Clamp((int)Math.Ceiling(edit.RepaintEnd * config.LatentRate), 0, frames);
                if (end <= start)
                {
                    throw new ArgumentException(
                        $"ACE-Step 'repaint' span [{edit.RepaintStart:0.00}, {edit.RepaintEnd:0.00}] s covers no latent frame at {config.LatentRate} Hz.");
                }
                for (int i = start; i < end; i++)
                {
                    mask[i] = 1f;
                }
            }
            else
            {
                Array.Fill(mask, 1f);
            }
            Logs.Info($"[Audio][ACE-Step] Edit mode '{edit.Mode}': {frames} latent frames, {sourceFrames} from source, "
                + $"start sigma {edit.StartSigmaFraction:0.00} (parity-pending — not validated against real weights).");
            return new AceStep15EditPlan
            {
                SrcLatent = src,
                ChunkMask = mask,
                StartSigmaFraction = edit.StartSigmaFraction,
                // Upstream substitutes the tiled silence latent inside a repaint window; a continuation's tail has no
                // source at all, so the same rule gives it the right src row. Cover conditions on the whole source.
                SilenceMaskedFrames = edit.Mode != "cover",
            };
        }
        catch (Exception ex)
        {
            Logs.Error($"[Audio][ACE-Step] Failed to build the '{edit.Mode}' edit plan.", ex);
            src.Dispose();
            throw;
        }
    }

    /// <summary>VAE-encodes the source PCM to src latents <c>[1, frames, latentChannels]</c> using the same <c>EncodeMode</c> + transpose recipe the pipeline's silence latent uses; rows past the source are either the repeated final frame or zero (continuation, where the context falls back to the silence latent instead).</summary>
    private static unsafe Tensor EncodeSourceLatents(IBackend device, OobleckVae vae, AceStep15Config config,
        EditInputs edit, int frames, bool padWithLastFrame, out int sourceFrames)
    {
        if (!vae.CanEncode)
        {
            throw new NotSupportedException(
                $"ACE-Step '{edit.Mode}' needs the Oobleck VAE encoder to turn the source clip into src latents, but the "
                + "loaded VAE checkpoint is decode-only.");
        }
        int channels = Math.Max(1, vae.AudioChannels);
        int available = Math.Min(edit.Left.Length, edit.Right.Length) / config.SamplesPerLatent;
        if (available < 1)
        {
            throw new ArgumentException(
                $"The ACE-Step '{edit.Mode}' source is shorter than one latent frame "
                + $"({config.SamplesPerLatent} samples at {config.SampleRate} Hz).");
        }
        int encodeFrames = Math.Min(available, frames);
        int samples = encodeFrames * config.SamplesPerLatent;
        Tensor pcm = new Tensor(new TensorShape(1, channels, samples), DType.F32);
        float* pcmPtr = (float*)pcm.DataPointer;
        for (int c = 0; c < channels; c++)
        {
            float[] source = c == 0 ? edit.Left : edit.Right;
            new ReadOnlySpan<float>(source, 0, samples).CopyTo(new Span<float>(pcmPtr + (long)c * samples, samples));
        }
        Tensor latent;
        try
        {
            device.PreloadWeights(vae.EnumerateWeights());
            latent = vae.EncodeMode(device, pcm);
            device.Sync();
            device.FreeWeights(vae.EnumerateWeights());
        }
        catch (Exception ex)
        {
            Logs.Error($"[Audio][ACE-Step] Oobleck encode of the '{edit.Mode}' source failed.", ex);
            pcm.Dispose();
            throw;
        }
        pcm.Dispose();
        int latentFrames = (int)latent.Shape[2];
        Tensor rows = new Tensor(new TensorShape(1, latentFrames, config.LatentChannels), DType.F32);
        device.Transpose2D(rows, latent, config.LatentChannels, latentFrames);
        latent.Dispose();
        sourceFrames = Math.Min(latentFrames, frames);
        if (latentFrames == frames)
        {
            return rows;
        }
        Tensor fitted = new Tensor(new TensorShape(1, frames, config.LatentChannels), DType.F32);
        float* sourceRows = (float*)rows.DataPointer;
        float* destination = (float*)fitted.DataPointer;
        new Span<float>(destination, (int)fitted.Shape.ElementCount).Clear();
        for (int i = 0; i < frames; i++)
        {
            int take = i < sourceFrames ? i : padWithLastFrame ? sourceFrames - 1 : -1;
            if (take < 0)
            {
                continue;
            }
            Buffer.MemoryCopy(sourceRows + (long)take * config.LatentChannels,
                destination + (long)i * config.LatentChannels, config.LatentChannels * 4, config.LatentChannels * 4);
        }
        rows.Dispose();
        return fitted;
    }

    private const string V1LyricVocabUrl =
        "https://raw.githubusercontent.com/ace-step/ACE-Step/main/acestep/models/lyrics_utils/vocab.json";

    /// <summary>ACE-Step v1 (3.5B) from the Comfy all-in-one single file: DiT + Music-DCAE + ADaMoS vocoder + UMT5-base all come from the selected checkpoint; only the tiny lyric-tokenizer vocab self-heals from the upstream repo. The v1 pipeline has no audio-edit or LM-planner path — those requests refuse loudly.</summary>
    private static async Task<IMusicRunner> LoadV1Async(MusicLoadContext context, string mainPath, CancellationToken cancel)
    {
        string lyricVocabPath = AudioModelRoot.SharedFile("acestep_v1_lyric_tokenizer.json");
        await AudioFileFetcher.EnsureAsync(V1LyricVocabUrl, lyricVocabPath, cancel).ConfigureAwait(false);

        // The CPU kernels are F32-only; GPU backends read the bf16 checkpoint as it is.
        bool castToF32 = context.Backend.Device.IsCpu;
        using LoadScope scope = new();
        (Dictionary<string, Tensor> ditWeights, Dictionary<string, Tensor> dcaeWeights,
            Dictionary<string, Tensor> vocoderWeights, Dictionary<string, Tensor> textWeights,
            SafeTensorsLoader loader) = AceStepCheckpointConverter.LoadV1AllInOne(mainPath, castToF32);
        scope.Add(loader);

        AceStepConfig config = new AceStepConfig();
        AceStepDit dit = scope.Add(new AceStepDit(config));
        dit.LoadWeights(ditWeights);
        MusicDcaeDecoder dcae = new MusicDcaeDecoder();
        dcae.LoadWeights(dcaeWeights);
        AdaMosHiFiGanV1 vocoder = new AdaMosHiFiGanV1();
        vocoder.LoadWeights(vocoderWeights);
        T5TextEncoder textEncoder = scope.Add(new T5TextEncoder(T5TextEncoderConfig.Umt5Base));
        textEncoder.LoadWeights(textWeights);
        // Upstream tokenizes the tags uncleaned with the Hugging Face tokenizer.json of umT5 (no byte fallback).
        T5Tokenizer textTokenizer = T5Tokenizer.CreateUmt5(256, SentencePieceIdOptions.HuggingFaceFast);
        AceStepLyricTokenizer lyricTokenizer = AceStepLyricTokenizer.FromTokenizerJson(lyricVocabPath);

        AceStepPipeline pipeline = scope.Add(new AceStepPipeline(context.Backend, dit, dcae, vocoder, config));
        Logs.Info($"[Audio][ACE-Step] Loaded v1 3.5B all-in-one '{Path.GetFileName(mainPath)}' "
            + "(44.1 kHz stereo; DiT, DCAE, vocoder and UMT5 all from the selected checkpoint).");

        MusicAudio Synth(IBackend device, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (request.Continuation is not null || request.Repaint is not null || request.Cover is not null)
            {
                throw new NotSupportedException(
                    "ACE-Step v1 has no audio-conditioned edit path — continuation/repaint/cover are ACE-Step 1.5 features. "
                    + "Pick a 1.5 checkpoint or remove the Source Audio.");
            }
            if (MusicRequestValidator.PlannerSelected(request.LmModel))
            {
                throw new NotSupportedException("The 5 Hz LM planner is ACE-Step 1.5 only — set ACE-Step LM Planner to none for v1 checkpoints.");
            }
            double v1Limit = new AceStepMusicRecipe().ConstraintsFor("v1").MaxDurationSeconds!.Value;
            if (request.Duration.Filled() > v1Limit)
            {
                throw new ArgumentOutOfRangeException(nameof(MusicRequest.Duration), request.Duration,
                    $"ACE-Step v1 renders at most {v1Limit:0} s; {request.Duration:0.###} s was requested. Lower the duration.");
            }
            AceStepPipeline.GuidanceMode guidanceMode = AceStepRequestRules.V1Guidance(request.GuidanceType);
            AceStepPipeline.SamplerMode sampler = AceStepRequestRules.V1Solver(request.InferMethod);

            // Upstream v1 conditions on the raw tag string via UMT5 (no SFT prompt template — that is 1.5's).
            // ERG defaults ON, matching upstream pipeline_ace_step.py.
            bool ergTag = request.UseErgTag ?? true;
            bool ergLyric = request.UseErgLyric ?? true;
            bool ergDiffusion = request.UseErgDiffusion ?? true;
            string tags = string.IsNullOrWhiteSpace(request.Genre) ? "pop" : request.Genre;
            IReadOnlyList<int> rawIds = textTokenizer.EncodeRaw(tags);
            int[] tokens = new int[rawIds.Count + 1];
            for (int i = 0; i < rawIds.Count; i++)
            {
                tokens[i] = rawIds[i];
            }
            tokens[^1] = T5Tokenizer.EosTokenId;
            Tensor textEmbeds;
            Tensor? ergTextEmbeds = null;
            try
            {
                device.PreloadWeights(textEncoder.EnumerateWeights());
                Tensor batch = textEncoder.Encode(device, [tokens], [T5Tokenizer.CreateAttentionMask(tokens)]);
                textEmbeds = CfgHelper.SliceBatchElement(batch, 0, tokens.Length, 768);
                batch.Dispose();
                if (ergTag)
                {
                    Tensor weak = textEncoder.EncodeWithQScale(device, [tokens], (8, 10, 0.01f),
                        [T5Tokenizer.CreateAttentionMask(tokens)]);
                    ergTextEmbeds = CfgHelper.SliceBatchElement(weak, 0, tokens.Length, 768);
                    weak.Dispose();
                }
            }
            finally
            {
                device.Sync();
                device.FreeWeights(textEncoder.EnumerateWeights());
            }
            try
            {
                string? lyrics = V1LyricsOf(request);
                int[] lyricIds = string.IsNullOrWhiteSpace(lyrics) ? []
                    : lyricTokenizer.TokenizeLyrics(lyrics,
                        string.IsNullOrWhiteSpace(request.VocalLanguage) ? null : request.VocalLanguage);
                (float[] left, float[] right, int _, int _) = pipeline.Generate(
                    textEmbeds, lyricIds, Math.Max(request.Duration.Filled(), 1d),
                    steps: request.InferSteps is > 0 ? request.InferSteps : null,
                    guidance: request.CfgScale is > 0 ? (float)request.CfgScale.Filled() : null,
                    guidanceMode: guidanceMode,
                    sampler: sampler,
                    seed: request.Seed ?? 0,
                    ergTextEmbeds: ergTextEmbeds,
                    useErgLyric: ergLyric,
                    useErgDiffusion: ergDiffusion,
                    onDecodePart: progress is null ? null : (done, total) => progress.Report(MusicStageNames.Decode, done, total),
                    onProgress: progress is null ? null : p => progress.Report(MusicStageNames.Denoise, p.Step, p.TotalSteps));
                return MusicAudio.Stereo(left, right);
            }
            finally
            {
                textEmbeds.Dispose();
                ergTextEmbeds?.Dispose();
            }
        }

        // MusicDcaeDecoder / AdaMosHiFiGanV1 are not IDisposable: their tensors are loader views (F32 copies on CPU).
        IMusicRunner runner = new MusicRunner(44100, Synth,
            pipeline as IDisposable, dit as IDisposable, textEncoder as IDisposable, loader);
        scope.Commit();
        return runner;
    }

    /// <summary>Loads the shipped silence latent (fp32 [1, 64, 15000]) into the pipeline's src-latent slot, transposed to per-frame rows. An absent file keeps the VAE-recompute fallback.</summary>
    private static unsafe void LoadSilenceLatent(AceStepPipeline15 pipeline, string? weightsDirectory)
    {
        try
        {
            string path = Path.Combine(weightsDirectory ?? string.Empty, "acestep-v15-silence_latent.pt");
            if (!File.Exists(path))
            {
                return;
            }
            using AnyFormatCheckpointLoader loader = new AnyFormatCheckpointLoader();
            loader.Load(path);
            Tensor raw = loader.GetAllTensors().Values.FirstOrDefault()
                ?? throw new InvalidDataException("silence_latent.pt contained no tensor.");
            Tensor f32 = raw.DType == DType.F32 ? raw : raw.CastTo(DType.F32);
            int channels = (int)f32.Shape[1];
            int frames = (int)f32.Shape[2];
            Tensor rows = new Tensor(new TensorShape(frames, channels), DType.F32);
            float* source = (float*)f32.DataPointer;
            float* destination = (float*)rows.DataPointer;
            for (int c = 0; c < channels; c++)
            {
                for (int i = 0; i < frames; i++)
                {
                    destination[(long)i * channels + c] = source[(long)c * frames + i];
                }
            }
            if (!ReferenceEquals(f32, raw))
            {
                f32.Dispose();
            }
            pipeline.SetSilenceLatent(rows);
            Logs.Info($"[Audio][ACE-Step] Loaded shipped silence latent ({frames} frames).");
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Audio][ACE-Step] Could not load silence_latent.pt ({ex.Message}) — using VAE recompute.");
        }
    }

    /// <summary>Decoded editing-mode source plus the resolved timing for one request.</summary>
    private sealed record EditInputs
    {
        /// <summary>"continuation", "repaint", or "cover".</summary>
        public required string Mode { get; init; }

        /// <summary>Source left channel at the VAE's 48 kHz rate.</summary>
        public required float[] Left { get; init; }

        /// <summary>Source right channel (a copy of the left for mono sources).</summary>
        public required float[] Right { get; init; }

        /// <summary>Source clip length in seconds.</summary>
        public required double SourceSeconds { get; init; }

        /// <summary>Total length the DiT generates (source + tail for continuation, source alone otherwise).</summary>
        public required double TotalSeconds { get; init; }

        /// <summary>Repaint span start in seconds (unused for other modes).</summary>
        public required double RepaintStart { get; init; }

        /// <summary>Repaint span end in seconds (unused for other modes).</summary>
        public required double RepaintEnd { get; init; }

        /// <summary>Schedule entry point: 1 for continuation/repaint, the clamped cover strength for cover.</summary>
        public required float StartSigmaFraction { get; init; }
    }

    /// <summary>Lazily loads and caches the 5 Hz LM planner ("0.6b"/"4b") from the official repos; disposed with the runner.</summary>
    private sealed class PlannerHolder : IDisposable
    {
        private readonly List<IDisposable> _loaders = [];
        private AceStepLmPlanner? _planner;
        private string _kind = "";

        public AceStepLmPlanner GetOrLoad(string kind)
        {
            string want = kind.Contains("4b", StringComparison.Ordinal) ? "4b" : "0.6b";
            if (_planner is not null && _kind == want)
            {
                return _planner;
            }
            _planner?.Dispose();
            string repo = want == "4b" ? "ACE-Step/acestep-5Hz-lm-4B" : "ACE-Step/acestep-5Hz-lm-0.6B";
            Logs.Info($"[Audio][ACE-Step] Loading 5 Hz LM planner '{repo}'...");
            (IReadOnlyDictionary<string, Tensor> weights, IDisposable[] loaders) =
                AudioCheckpoints.LoadAsync(repo, "music", CancellationToken.None).ConfigureAwait(false).GetAwaiter().GetResult();
            _loaders.AddRange(loaders);
            _planner = new AceStepLmPlanner(want == "4b" ? AceStepLmPlanner.Config4B : AceStepLmPlanner.Config0_6B, weights);
            _kind = want;
            return _planner;
        }

        public void Dispose()
        {
            _planner?.Dispose();
            foreach (IDisposable loader in _loaders)
            {
                loader.Dispose();
            }
        }
    }

    /// <summary>The lyrics the model is sent: the caller's, or the model's own instrumental tag when the song is to have none (an empty prompt, or <c>Instrumental</c>).</summary>
    internal static string LyricsOf(MusicRequest request)
        => request.Instrumental || string.IsNullOrWhiteSpace(request.Prompt) ? "[Instrumental]" : request.Prompt;

    /// <summary>The lyrics ACE-Step v1 is sent: the caller's, or the instrumental tag for a song with no singing. An empty prompt stays empty, as before.</summary>
    internal static string? V1LyricsOf(MusicRequest request)
        => request.Instrumental ? "[Instrumental]" : request.Prompt;
}
