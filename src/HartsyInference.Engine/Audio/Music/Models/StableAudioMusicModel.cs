using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Pipelines;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>Stable Audio Open Small (<c>stabilityai/stable-audio-open-small</c>, via the ungated <c>FastVideo/stable-audio-open-small-Diffusers</c> repack) — T5-base prompt encode → rectified-flow DiT ping-pong denoise (8 steps, no CFG, ARC-distilled) → Oobleck VAE decode → 44.1 kHz stereo, up to ~11.89 s.</summary>
internal static class StableAudioMusicModel
{
    private const string Repo = "FastVideo/stable-audio-open-small-Diffusers";
    private const string T5Repo = "google-t5/t5-base";
    private const string Transformer = "transformer/diffusion_pytorch_model.safetensors";
    private const string Vae = "vae/diffusion_pytorch_model.safetensors";
    private const string Conditioner = "conditioner/diffusion_pytorch_model.safetensors";
    private const string T5 = "model.safetensors";

    private static readonly (string Name, double Weight)[] Weights = [(MusicStageNames.Denoise, 95), (MusicStageNames.Decode, 5)];

    internal static MusicModelDescriptor Descriptor { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        CacheKey = _ => Repo,
        LoadAsync = LoadAsync,
        Stages = _ => Weights,
    };

    private static Action<GenerationProgress>? Denoise(StagedProgress? progress)
        => progress is null ? null : p => progress.Report(MusicStageNames.Denoise, p.Step, p.TotalSteps);

    private static Action<int, int>? DecodeParts(StagedProgress? progress)
        => progress is null ? null : (done, total) => progress.Report(MusicStageNames.Decode, done, total);

    /// <summary>Only inspect installed files. Repository downloads and link maintenance belong to the loader.</summary>
    internal static StableAudioHostProfile? ReadSmallInventory()
    {
        string folder = AudioModelCache.RepoDirectoryPath(Repo, "music");
        string text = AudioModelCache.RepoDirectoryPath(T5Repo, "music");
        string? dit = AudioModelCache.FindLocalFile(folder, Transformer, []);
        string? vae = AudioModelCache.FindLocalFile(folder, Vae, []);
        string? cond = AudioModelCache.FindLocalFile(folder, Conditioner, []);
        string? t5 = AudioModelCache.FindLocalFile(text, T5, []);
        if (dit is null || vae is null || cond is null || t5 is null) return null;
        return StableAudioHostProfile.Read(SafeTensorHeaderReader.Read(dit).Tensors, SafeTensorHeaderReader.Read(vae).Tensors,
            SafeTensorHeaderReader.Read(cond).Tensors, SafeTensorHeaderReader.Read(t5).Tensors);
    }

    private static async Task<IMusicRunner> LoadAsync(MusicLoadContext context, AudioModelSelector selector, CancellationToken cancel)
    {
        Task<string> ditPath = AudioModelCache.GetAsync(Repo, Transformer, category: "music", ct: cancel);
        Task<string> vaePath = AudioModelCache.GetAsync(Repo, Vae, category: "music", ct: cancel);
        Task<string> condPath = AudioModelCache.GetAsync(Repo, Conditioner, category: "music", ct: cancel);
        Task<string> t5Path = AudioModelCache.GetAsync(T5Repo, T5, category: "music", ct: cancel);
        await Task.WhenAll(ditPath, vaePath, condPath, t5Path).ConfigureAwait(false);
        cancel.ThrowIfCancellationRequested();

        using LoadScope scope = new();
        SafeTensorsLoader ditLoader = scope.Add(new SafeTensorsLoader()), vaeLoader = scope.Add(new SafeTensorsLoader());
        SafeTensorsLoader condLoader = scope.Add(new SafeTensorsLoader());
        ditLoader.Load(ditPath.Result);
        vaeLoader.Load(vaePath.Result);
        condLoader.Load(condPath.Result);
        SafeTensorsLoader t5Loader = scope.Add(new SafeTensorsLoader());
        t5Loader.Load(t5Path.Result);
        StableAudioHostProfile? inventory = null;
        if (context.Backend.Device.IsCpu && context.BeforeMusicLoad is { } admit)
        {
            inventory = StableAudioHostProfile.Read(ditLoader.Descriptors, vaeLoader.Descriptors, condLoader.Descriptors, t5Loader.Descriptors);
            if (inventory is not null) admit(inventory);
        }
        cancel.ThrowIfCancellationRequested();
        (StableAudioPipeline pipeline, StableAudioDit dit, OobleckVae vae) = BuildSmall(
            context.Backend, ditLoader.GetAllTensors(), vaeLoader.GetAllTensors(), condLoader.GetAllTensors());
        scope.Add(pipeline);
        scope.Add(dit);
        scope.Add(vae);
        StableAudioDitConfig config = dit.Config;

        cancel.ThrowIfCancellationRequested();
        T5TextEncoder textEncoder = scope.Add(new T5TextEncoder(T5TextEncoderConfig.T5Base));
        textEncoder.LoadWeights(t5Loader.GetAllTensors());
        T5Tokenizer tokenizer = scope.Add(new T5Tokenizer(maxLength: config.PromptTokens));

        Logs.Info($"[Audio][Stable Audio] Loaded Open Small (44.1 kHz stereo, up to {config.MaxLatentTokens * (double)config.VaeDownsample / config.SampleRate:0.0}s).");

        MusicAudio Synth(IBackend device, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            Tensor textEmbeds = EncodePrompt(device, textEncoder, PromptIds(tokenizer, request.Prompt, config.PromptTokens));
            try
            {
                (float[] left, float[] right, int _, int _) = pipeline.Generate(
                    textEmbeds, request.Duration.Filled(), steps: request.InferSteps, seed: request.Seed ?? 0,
                    onDecodePart: DecodeParts(progress), onProgress: Denoise(progress), cancel: ct);
                return MusicAudio.Stereo(left, right);
            }
            finally
            {
                textEmbeds.Dispose();
            }
        }

        IMusicRunner runner = new MusicRunner(config.SampleRate, Synth, pipeline, vae, dit, textEncoder, tokenizer,
            ditLoader, vaeLoader, condLoader, t5Loader) { HostProfile = inventory };
        scope.Commit();
        return runner;
    }

    /// <summary>Builds the Open Small pipeline from the diffusers-layout repack's three component files.</summary>
    internal static (StableAudioPipeline Pipeline, StableAudioDit Dit, OobleckVae Vae) BuildSmall(IBackend backend,
        IReadOnlyDictionary<string, Tensor> ditWeights, Dictionary<string, Tensor> vaeWeights, IReadOnlyDictionary<string, Tensor> condWeights)
    {
        using LoadScope scope = new();
        StableAudioDitConfig config = StableAudioDitConfig.OpenSmall;
        StableAudioDit dit = scope.Add(new StableAudioDit(config));
        dit.LoadWeights(ditWeights);
        OobleckVae vae = scope.Add(new OobleckVae(OobleckConfig.StableAudioOpen));
        vae.LoadWeights(OobleckKeyRemap.ToFlatSequentialLayout(vaeWeights, OobleckConfig.StableAudioOpen));
        StableAudioNumberEmbedder timing = new(minVal: 0f, maxVal: (float)config.TimingMaxSeconds);
        timing.LoadWeights(condWeights, "conditioners.seconds_total");
        StableAudioPipeline pipeline = new(backend, dit, vae, timing, config);
        scope.Commit();
        return (pipeline, dit, vae);
    }

    /// <summary>Comfy-Org's ungated copy of <c>stabilityai/stable-audio-open-1.0</c>'s <c>model.safetensors</c>, byte for byte
    /// (stable-audio-tools keys: the DiT under <c>model.model.</c>, the Oobleck VAE under <c>pretransform.model.</c>, the two
    /// timing conditioners under <c>conditioner.conditioners.</c>). It holds no text encoder: stable-audio-tools loads the
    /// stock T5-base beside it, and so does this loader.</summary>
    internal const string Open1Repo = "Comfy-Org/stable-audio-open-1.0";

    /// <summary>The all-in-one checkpoint's file name in <see cref="Open1Repo"/>.</summary>
    internal const string Open1File = "stable-audio-open-1.0.safetensors";

    /// <summary>Stable Audio Open 1.0: T5-base prompt → v-prediction EDM DiT with CFG over DPM++ 3M SDE (100 steps, CFG 7 by
    /// default) → Oobleck VAE → 44.1 kHz stereo, up to about 47.55 s.</summary>
    internal static MusicModelDescriptor Open1Descriptor { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        CacheKey = selector => string.IsNullOrEmpty(selector.LocalPath) ? Open1Repo : selector.LocalPath,
        ResolveFiles = (_, _) => Task.FromResult<IReadOnlyList<AudioModelFile>>(
            [new AudioModelFile("model.safetensors", Repo: T5Repo), new AudioModelFile(Open1File)]),
        LoadAsync = LoadOpen1Async,
        Stages = _ => Weights,
    };

    private static async Task<IMusicRunner> LoadOpen1Async(MusicLoadContext context, AudioModelSelector selector, CancellationToken cancel)
    {
        string path = !string.IsNullOrEmpty(selector.LocalPath) ? selector.LocalPath
            : await AudioModelCache.GetAsync(Open1Repo, Open1File, category: "music", ct: cancel).ConfigureAwait(false);
        string t5Path = await AudioModelCache.GetAsync(T5Repo, "model.safetensors", category: "music", ct: cancel).ConfigureAwait(false);
        using LoadScope scope = new();
        SafeTensorsLoader loader = scope.Add(new SafeTensorsLoader());
        loader.Load(path);
        Dictionary<string, Tensor> all = loader.GetAllTensors();

        (StableAudioPipeline pipeline, StableAudioDit dit, OobleckVae vae) = BuildOpen1(context.Backend, all, path);
        scope.Add(pipeline);
        scope.Add(dit);
        scope.Add(vae);
        StableAudioDitConfig config = dit.Config;

        SafeTensorsLoader t5Loader = scope.Add(new SafeTensorsLoader());
        t5Loader.Load(t5Path);
        T5TextEncoder textEncoder = scope.Add(new T5TextEncoder(T5TextEncoderConfig.T5Base));
        textEncoder.LoadWeights(t5Loader.GetAllTensors());
        T5Tokenizer tokenizer = scope.Add(new T5Tokenizer(maxLength: config.PromptTokens));

        Logs.Info($"[Audio][Stable Audio] Loaded Open 1.0 (44.1 kHz stereo, up to {config.MaxLatentTokens * (double)config.VaeDownsample / config.SampleRate:0.0}s).");

        MusicAudio Synth(IBackend device, MusicRequest request, StagedProgress? progress, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            Tensor textEmbeds = EncodePrompt(device, textEncoder, PromptIds(tokenizer, request.Prompt, config.PromptTokens));
            try
            {
                (float[] left, float[] right, int _, int _) = pipeline.GenerateVPrediction(
                    textEmbeds, secondsStart: 0, request.Duration.Filled(), request.InferSteps.Filled(),
                    (float)request.CfgScale.Filled(), onDecodePart: DecodeParts(progress), seed: request.Seed ?? 0,
                    onProgress: Denoise(progress), cancel: ct);
                return MusicAudio.Stereo(left, right);
            }
            finally
            {
                textEmbeds.Dispose();
            }
        }

        IMusicRunner runner = new MusicRunner(config.SampleRate, Synth, pipeline, vae, dit, textEncoder, tokenizer, loader, t5Loader);
        scope.Commit();
        return runner;
    }

    /// <summary>Builds the Open 1.0 pipeline from the all-in-one checkpoint's tensors; <paramref name="source"/> names the file in errors.</summary>
    internal static (StableAudioPipeline Pipeline, StableAudioDit Dit, OobleckVae Vae) BuildOpen1(
        IBackend backend, IReadOnlyDictionary<string, Tensor> all, string source)
    {
        Dictionary<string, Tensor> ditWeights = Strip(all, "model.model.");
        StableAudioDitConfig config = StableAudioDitConfig.FromWeights(ditWeights);
        if (!config.HasSecondsStart)
            throw new NotSupportedException($"'{source}' is a Stable Audio Open Small DiT; use the stableaudio model for it.");
        using LoadScope scope = new();
        StableAudioDit dit = scope.Add(new StableAudioDit(config));
        dit.LoadWeights(ditWeights);

        OobleckConfig vaeConfig = OobleckConfig.StableAudioOpen;
        OobleckVae vae = scope.Add(new OobleckVae(vaeConfig));
        vae.LoadWeights(OobleckKeyRemap.ToFlatSequentialLayout(Strip(all, "pretransform.model."), vaeConfig));

        StableAudioNumberEmbedder total = new(minVal: 0f, maxVal: (float)config.TimingMaxSeconds);
        total.LoadWeights(all, "conditioner.conditioners.seconds_total");
        StableAudioNumberEmbedder start = new(minVal: 0f, maxVal: (float)config.TimingMaxSeconds);
        start.LoadWeights(all, "conditioner.conditioners.seconds_start");
        StableAudioPipeline pipeline = new(backend, dit, vae, total, config, start);
        scope.Commit();
        return (pipeline, dit, vae);
    }

    /// <summary>The prompt's T5 states. The encoder's weights leave the device afterwards, also when the encode fails.</summary>
    private static Tensor EncodePrompt(IBackend device, T5TextEncoder textEncoder, int[] promptIds)
    {
        try
        {
            Tensor states = textEncoder.Encode(device, [promptIds]);
            device.Sync();
            return states;
        }
        finally
        {
            device.FreeWeights(textEncoder.EnumerateWeights());
        }
    }

    /// <summary>The prompt's T5 ids without padding: up to <paramref name="maxTokens"/> − 1 pieces, then EOS. The official
    /// conditioner pads to <paramref name="maxTokens"/>, masks the padding in the encoder and zeroes its output rows, so the
    /// real rows equal what these unpadded ids give; the pipeline adds the zero rows.</summary>
    internal static int[] PromptIds(T5Tokenizer tokenizer, string prompt, int maxTokens)
    {
        IReadOnlyList<int> pieces = tokenizer.EncodeRaw(prompt);
        int count = Math.Min(pieces.Count, maxTokens - 1);
        int[] ids = new int[count + 1];
        for (int i = 0; i < count; i++)
            ids[i] = pieces[i];
        ids[count] = T5Tokenizer.EosTokenId;
        return ids;
    }

    /// <summary>The entries under <paramref name="prefix"/>, with the prefix removed.</summary>
    private static Dictionary<string, Tensor> Strip(IReadOnlyDictionary<string, Tensor> all, string prefix) =>
        all.Where(kv => kv.Key.StartsWith(prefix, StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key[prefix.Length..], kv => kv.Value, StringComparer.Ordinal);
}

