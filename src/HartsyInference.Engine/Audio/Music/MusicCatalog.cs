using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Codecs.EnCodec;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>The music model registry: catalog id → descriptor, plus the shared runner cache and the local-checkpoint resolution the placed-weights families (ACE-Step, YuE) use.</summary>
internal static class MusicCatalog
{
    private const int T5MaxTokens = 256;

    /// <summary>The descriptor of <paramref name="id"/>, or null when none is registered.</summary>
    internal static MusicModelDescriptor? TryResolve(string id) => Registry.TryGetValue(id ?? string.Empty, out MusicModelDescriptor? descriptor) ? descriptor : null;

    /// <summary>Resolves a catalog id to its descriptor, or throws naming what is available.</summary>
    internal static MusicModelDescriptor Resolve(string id)
    {
        if (Registry.TryGetValue(id ?? string.Empty, out MusicModelDescriptor? descriptor))
        {
            return descriptor;
        }
        throw new NotSupportedException(
            $"No music model '{id}' is registered. Available: {string.Join(", ", Registry.Keys)} "
            + "(pass a variant as 'id:variant', e.g. 'acestep:turbo').");
    }

    /// <summary>MusicGen (facebook/musicgen-{small,medium,large}) — 32 kHz; size inferred from the checkpoint.</summary>
    internal static MusicModelDescriptor MusicGen { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        CacheKey = selector => ResolveMusicGenRepo(selector.Variant),
        ResolveFiles = (selector, cancel) => ResolveMusicGenFilesAsync(ResolveMusicGenRepo(selector.Variant), audioGen: false, cancel),
        LoadAsync = (context, selector, cancel) => LoadMusicGenFamilyAsync(ResolveMusicGenRepo(selector.Variant), audioGen: false, cancel,
            context.Backend.Device.IsCpu ? context.BeforeMusicLoad : null),
        Stages = _ => [(MusicStageNames.Tokens, 1)],
    };

    /// <summary>AudioGen (facebook/audiogen-medium) — sound effects at 16 kHz.</summary>
    internal static MusicModelDescriptor AudioGen { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        CacheKey = _ => AudioGenInventory.Medium,
        ResolveFiles = (_, cancel) => ResolveMusicGenFilesAsync(AudioGenInventory.Medium, audioGen: true, cancel),
        LoadAsync = (context, _, cancel) => LoadMusicGenFamilyAsync(AudioGenInventory.Medium, audioGen: true, cancel,
            context.Backend.Device.IsCpu ? context.BeforeMusicLoad : null),
        Stages = _ => [(MusicStageNames.Tokens, 1)],
    };

    /// <summary>Mirrors <see cref="LoadMusicGenFamilyAsync"/>'s branch: the AudioCraft layout (separate decoder,
    /// codec and a standalone T5) versus the single combined checkpoint small/medium ship. Weights last.</summary>
    private static async Task<IReadOnlyList<AudioModelFile>> ResolveMusicGenFilesAsync(string repo, bool audioGen,
        CancellationToken cancel)
    {
        bool audioCraft = audioGen || repo.Contains("large", StringComparison.OrdinalIgnoreCase);
        if (audioCraft)
        {
            string t5Repo = audioGen ? AudioGenInventory.TextRepo : "google-t5/t5-base";
            return
            [
                new AudioModelFile("pytorch_model.bin", Repo: t5Repo),
                new AudioModelFile("compression_state_dict.bin"),
                new AudioModelFile("state_dict.bin"),
            ];
        }
        bool safetensors = await AudioModelCache.ExistsAsync(repo, "model.safetensors", "music", ct: cancel).ConfigureAwait(false);
        return [new AudioModelFile(safetensors ? "model.safetensors" : "pytorch_model.bin")];
    }

    private static Dictionary<string, MusicModelDescriptor>? _registry;

    // Built on first use, not in a static initializer: the descriptor properties would still be null if the map were
    // materialized while this type's static initializers were still running.
    private static Dictionary<string, MusicModelDescriptor> Registry => _registry ??= new(StringComparer.OrdinalIgnoreCase)
    {
        ["musicgen"] = MusicGen,
        ["audiogen"] = AudioGen,
        [AudioWeightsCatalog.AceStepId] = AceStepMusicModel.Descriptor,
        [AudioWeightsCatalog.YueId] = YueMusicModel.Descriptor,
        ["groovamusic"] = GroovaMusicModel.Descriptor,
        ["heartmula"] = HeartMulaMusicModel.Descriptor,
        ["minimaxmusic3"] = MiniMaxMusic3MusicModel.Descriptor,
            ["yue2"] = Yue2MusicModel.Descriptor,
        [AceFlashMusicModel.Id] = AceFlashMusicModel.Descriptor,
        ["stableaudio"] = StableAudioMusicModel.Descriptor,
        ["stable-audio-open-1.0"] = StableAudioMusicModel.Open1Descriptor,
        ["controlfoley"] = ControlFoleyMusicModel.Descriptor,
    };

    /// <summary>Resolves a placed checkpoint for the registry-backed families: an explicit local path wins, then the registered variant file (or, for folder checkpoints, the variant directory) under the family's weights dir.</summary>
    internal static string ResolveLocalCheckpoint(string familyId, AudioModelSelector selector)
    {
        if (!string.IsNullOrEmpty(selector.LocalPath))
        {
            // Folder-checkpoint families: the generic resolver matches the first weights FILE it finds under
            // the models tree, but these loaders take the variant DIRECTORY (sharded set + sidecars) — hand
            // them the containing folder or the load dies with "checkpoint folder not found: …/model-00001….safetensors".
            return AudioWeightsCatalog.IsFolderCheckpoint(familyId) && File.Exists(selector.LocalPath)
                ? Path.GetDirectoryName(selector.LocalPath)! : selector.LocalPath;
        }
        string baseDirectory = AudioModelRoot.WeightsDirectory("music", familyId);
        string variant = AudioWeightsCatalog.NormalizeVariant(familyId, selector.Variant);
        ModelAsset? primary = AudioWeightsCatalog.Primary(familyId, variant);
        // Folder-checkpoint families (YuE) load a whole variant DIRECTORY; the download set lands in "{variant}/…".
        if (AudioWeightsCatalog.IsFolderCheckpoint(familyId))
        {
            // The downloader's folder for the variant (the primary's TargetName is "{variant}/model-00001-…"), so the
            // loader reads where a download writes, also when the family folder is spelled in another case on disk.
            if (primary is not null)
            {
                return Path.GetDirectoryName(ModelDownloader.TargetPath(primary))!;
            }
            return string.IsNullOrEmpty(variant) ? baseDirectory : Path.Combine(baseDirectory, variant);
        }
        if (primary is not null)
        {
            return ModelDownloader.TargetPath(primary);
        }
        return string.IsNullOrEmpty(variant) ? baseDirectory : Path.Combine(baseDirectory, variant);
    }

    private static string ResolveMusicGenRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        if (id.Contains('/', StringComparison.Ordinal))
        {
            return id;
        }
        if (id.Contains("large", StringComparison.OrdinalIgnoreCase))
        {
            return "facebook/musicgen-large";
        }
        return id.Contains("medium", StringComparison.OrdinalIgnoreCase) ? "facebook/musicgen-medium" : MusicGenHostProfile.Small;
    }

    /// <summary>The model's effective generation length after applying the trained window.</summary>
    internal static float Seconds(MusicRequest request, bool audioGen) =>
        (float)Math.Clamp(request.Duration.Filled(), 1d, MusicRecipeRegistry.MaxDurationSeconds(audioGen ? "audiogen" : "musicgen"));

    /// <summary>Nonpositive guidance selects the model default, as does an omitted value.</summary>
    internal static float? Guidance(MusicRequest request) => request.CfgScale is > 0 ? (float)request.CfgScale.Filled() : null;

    /// <summary>Loads a MusicGen-family checkpoint (decoder + EnCodec + T5 conditioner).</summary>
    private static async Task<IMusicRunner> LoadMusicGenFamilyAsync(string repo, bool audioGen, CancellationToken cancel,
        Action<MusicHostProfile>? beforeLoad = null)
    {
        using LoadScope scope = new();
        MusicGenHostProfile? inventory = null;
        Dictionary<string, Tensor> decoderWeights;
        Dictionary<string, Tensor> codecWeights;
        Dictionary<string, Tensor> textWeights;
        IDisposable decoderLoader;
        IDisposable? codecLoader = null;
        IDisposable? textLoader = null;
        // AudioGen — and MusicGen large, whose combined HF file is sharded — load from the AudioCraft single-file
        // pickles instead: decoder = state_dict.bin, EnCodec = compression_state_dict.bin, T5 = a standalone repo.
        bool audioCraft = audioGen || repo.Contains("large", StringComparison.OrdinalIgnoreCase);
        if (audioCraft)
        {
            string decoderPath = await AudioModelCache.GetAsync(repo, "state_dict.bin", category: "music", ct: cancel).ConfigureAwait(false);
            string codecPath = await AudioModelCache.GetAsync(repo, "compression_state_dict.bin", category: "music", ct: cancel).ConfigureAwait(false);
            // AudioGen conditions on t5-LARGE (enc_to_dec_proj input = 1024); MusicGen-large uses t5-base.
            string t5Repo = audioGen ? AudioGenInventory.TextRepo : "google-t5/t5-base";
            string t5Path = await AudioModelCache.GetAsync(t5Repo, "pytorch_model.bin", category: "music", ct: cancel).ConfigureAwait(false);
            cancel.ThrowIfCancellationRequested();
            AudioGenInventory.Snapshot? snapshot = beforeLoad is not null && audioGen
                ? AudioGenInventory.Capture(decoderPath, codecPath, t5Path) : null;
            if (snapshot is not null)
            {
                inventory = snapshot.Profile;
                beforeLoad!(inventory);
                LoadScope owner = scope.Add(new LoadScope());
                decoderLoader = owner;
                decoderWeights = AudioGenInventory.PrepareDecoder(snapshot.Decoder.Open(owner, cancel), owner);
                codecWeights = AudioGenInventory.PrepareTower(snapshot.Codec.Open(owner, cancel), owner, text: false);
                textWeights = AudioGenInventory.PrepareTower(snapshot.Text.Open(owner, cancel), owner, text: true);
            }
            else
            {
                (decoderWeights, decoderLoader) = MusicGenCheckpointConverter.LoadDecoderAny(decoderPath, castToF32: true);
                scope.Add(decoderLoader);
                (codecWeights, codecLoader) = MusicGenCheckpointConverter.LoadEnCodecAny(codecPath, castToF32: true);
                scope.Add(codecLoader);
                (textWeights, textLoader) = MusicGenCheckpointConverter.LoadTextEncoderAny(t5Path, castToF32: true);
                scope.Add(textLoader);
            }
        }
        else
        {
            // MusicGen small/medium ship one combined file: small = model.safetensors, medium = pytorch_model.bin.
            string path = await ResolveMusicGenCombinedAsync(repo, cancel).ConfigureAwait(false);
            // Each new runner opens the current file once. An older runner may still own a replaced checkpoint.
            (Dictionary<string, Tensor> raw, IDisposable handle) = MusicGenCheckpointConverter.ReadRaw(path);
            decoderLoader = scope.Add(handle);
            cancel.ThrowIfCancellationRequested();
            if (beforeLoad is not null && repo == MusicGenHostProfile.Small && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            {
                inventory = MusicGenHostProfile.Read(raw, static t => (t.DType, t.Shape));
                if (inventory is not null) beforeLoad(inventory);
            }
            decoderWeights = MusicGenCheckpointConverter.MapDecoderWeights(raw, castToF32: true);
            codecWeights = MusicGenCheckpointConverter.MapEnCodecWeights(raw, castToF32: true);
            textWeights = MusicGenCheckpointConverter.MapTextEncoderWeights(raw, castToF32: true);
        }

        MusicGenConfig config = audioGen ? MusicGenConfig.AudioGen : InferMusicGenSize(decoderWeights, repo);
        MusicGenDecoder decoder = scope.Add(new MusicGenDecoder(config));
        decoder.LoadWeights(decoderWeights, prefix: "model.decoder");
        EnCodec codec = new EnCodec(audioGen ? EnCodecConfig.EnCodec16kHz : EnCodecConfig.EnCodec32kHz);
        LoadScope? fusions = inventory is null ? null : scope.Add(new LoadScope());
        inventory?.PrepareCodec(codecWeights, fusions!);
        codec.LoadWeights(codecWeights);
        // AudioGen conditions on t5-large (dim 1024); MusicGen on t5-base.
        T5TextEncoderConfig textConfig = audioGen
            ? new T5TextEncoderConfig
            {
                DModel = 1024,
                DFf = 4096,
                DKv = 64,
                NumHeads = 16,
                NumLayers = 24,
                VocabSize = 32128,
                GatedFeedForward = false,
                UseReluActivation = true,
            }
            : T5TextEncoderConfig.T5Base;
        T5TextEncoder textEncoder = scope.Add(new T5TextEncoder(textConfig));
        textEncoder.LoadWeights(textWeights);
        T5Tokenizer tokenizer = scope.Add(new T5Tokenizer(maxLength: T5MaxTokens));
        cancel.ThrowIfCancellationRequested();

        MusicGenPipeline pipeline = new MusicGenPipeline(config, decoder, codec);
        Logs.Info($"[Audio][MusicGen] Loaded {repo} ({config.CodecSampleRate} Hz).");

        MusicAudio Synth(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            // Real-length ids + </s>, NO padding: the MusicGen decoder cross-attention has no encoder mask, so padded
            // T5 rows would swamp the text conditioning. HF appends EOS and masks pad — real-length+EOS is equivalent.
            IReadOnlyList<int> rawIds = tokenizer.EncodeRaw(request.Prompt);
            int[] tokens = new int[rawIds.Count + 1];
            for (int i = 0; i < rawIds.Count; i++)
            {
                tokens[i] = rawIds[i];
            }
            tokens[rawIds.Count] = T5Tokenizer.EosTokenId;
            Tensor textStates = EncodeMusicGenText(backend, textEncoder.EnumerateWeights(),
                () => textEncoder.Encode(backend, [tokens], [T5Tokenizer.CreateAttentionMask(tokens)]));
            try
            {
                // MusicGen/AudioGen are trained on windows of at most 30 s. Sampling knobs ride the request
                // (null = the model's own defaults: cfg_coef 3.0, temperature 1.0, top-k 250, top-p off).
                float[] samples = pipeline.Synthesize(backend, textStates, ct,
                    seconds: Seconds(request, audioGen), seed: request.Seed ?? 0,
                    guidance: Guidance(request),
                    temperature: request.Temperature is > 0 ? (float)request.Temperature.Value : null,
                    topK: request.TopK is > 0 ? request.TopK.Value : null,
                    topP: request.TopP is > 0 ? (float)request.TopP.Value : null,
                    onStep: progress is null ? null : (done, total) => progress.Report(MusicStageNames.Tokens, done, total));
                return MusicAudio.Mono(samples);
            }
            finally
            {
                textStates.Dispose();
            }
        }

        MusicRunner runner = new(config.CodecSampleRate, Synth, pipeline, textEncoder, tokenizer, fusions, decoderLoader, codecLoader, textLoader)
        {
            HostProfile = inventory,
        };
        scope.Commit();
        return runner;
    }

    /// <summary>T5 can promote weights partway through encoding. Release those device copies on every exit,
    /// transferring the states to the decoder only when both synchronization and release succeeded.</summary>
    internal static Tensor EncodeMusicGenText(IBackend backend, IEnumerable<Tensor> weights, Func<Tensor> encode)
    {
        Tensor? states = null;
        bool ready = false;
        try
        {
            states = encode();
            backend.Sync();
            ready = true;
            return states;
        }
        finally
        {
            MusicGenCleanup cleanup = new();
            bool released = false;
            try
            {
                backend.FreeWeights(weights);
                released = true;
            }
            catch (Exception error)
            {
                cleanup.Record(error);
            }
            if (!ready || !released) cleanup.Dispose(states);
            cleanup.Finish(ready);
        }
    }

    /// <summary>The MusicGen combined checkpoint: small ships model.safetensors; medium ships pytorch_model.bin.</summary>
    internal static async Task<string> ResolveMusicGenCombinedAsync(string repo, CancellationToken cancel)
    {
        // Use the same choice as prefetch. Offline a missing first choice refuses the download
        // before a file-not-found fallback could reach the installed checkpoint.
        IReadOnlyList<AudioModelFile> files = await ResolveMusicGenFilesAsync(repo, audioGen: false, cancel).ConfigureAwait(false);
        return await AudioModelCache.GetAsync(repo, files.Single().Name, category: "music", ct: cancel).ConfigureAwait(false);
    }

    /// <summary>Infers Small/Medium/Large from the decoder's final layer-norm width (1024/1536/2048).</summary>
    private static MusicGenConfig InferMusicGenSize(Dictionary<string, Tensor> decoderWeights, string repo)
    {
        int hidden = decoderWeights.TryGetValue("model.decoder.layer_norm.weight", out Tensor? finalNorm) ? (int)finalNorm.Shape[0] : 0;
        return hidden switch
        {
            1024 => MusicGenConfig.Small,
            1536 => MusicGenConfig.Medium,
            2048 => MusicGenConfig.Large,
            _ => throw new InvalidOperationException(
                $"MusicGen checkpoint '{repo}' has unrecognized decoder width {hidden} (expected 1024/1536/2048)."),
        };
    }
}
