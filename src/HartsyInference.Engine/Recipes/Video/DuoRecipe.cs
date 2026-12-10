using System.Diagnostics;
using System.Globalization;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Duo v1 (inclusionAI) recipe: MiniMax-H3's Ref2VA video and audio DiT with the Duo LoRA merged at load, the H3 video and
/// audio VAE decoders, and a <see cref="DuoSession"/> per generation. One instance serves the causal releases (Euler steps) and one the
/// distilled release (<paramref name="distilled"/>: clean estimate and re-noise). No Intent model and no speech recognizer run: the Intent rows and
/// the noise come from a run folder (see <see cref="DuoRecipePipeline.RunFolderKey"/>), so no text encoder is loaded. The reference is the
/// folder's encoded rows, or a portrait (the request's one reference image, or the folder's <c>referenceImage</c>) that the video VAE's
/// encoder encodes. Not verified on released weights.</summary>
public sealed class DuoRecipe(bool distilled = false) : IVideoRecipe
{
    /// <summary>The LoRA key prefix of a causal checkpoint.</summary>
    internal const string CausalFamilyPrefix = "models.student.";

    /// <summary>The LoRA key prefix of the distilled checkpoint.</summary>
    internal const string DistilledFamilyPrefix = "models.generator.";

    private const string FamilyId = "duo-v1";
    private const string DistilledId = "duo-v1-distill";
    private const long HugeDitBytes = 30L << 30;

    private static readonly string[] _causalIds = [FamilyId, "duo-v1-causal", "duo-v1-2-causal"];
    private static readonly string[] _distilledIds = [DistilledId];

    /// <inheritdoc/>
    public string Name => distilled ? DistilledId : FamilyId;

    /// <inheritdoc/>
    /// <remarks>No encoder reads a prompt: the text condition is the Intent rows of the run folder.</remarks>
    public PromptProfile? Prompt { get; } = new() { Kind = "video", Negative = "none", Supports = [] };

    /// <summary>The release's sampler (causal: 50 Euler steps at shift 1.0; distilled: 4 re-noised steps at shift 5.0; no guidance) at the
    /// upstream demo's 576x768 portrait size and 24 fps. The frame count is eight 17-frame blocks; a run folder with another block count
    /// needs its own count.</summary>
    public VideoDefaults Defaults { get; } = new VideoDefaults
    {
        Revision = 1, Steps = distilled ? DuoSchedule.DistillSteps : DuoSchedule.CausalSteps, CfgScale = 1f,
        FlowShift = (float)(distilled ? DuoSchedule.DistillShift : DuoSchedule.CausalShift),
        Width = 576, Height = 768, Frames = 136, Fps = DuoCodecSpec.Fps,
    };

    /// <inheritdoc/>
    /// <remarks>Whole 17-frame blocks. An off-grid count is refused, since the run folder fixes the length.</remarks>
    public VideoConstraints Constraints { get; } = new VideoConstraints { Frames = new FrameGrid(17, 17, FrameNormalization.Reject) };

    /// <inheritdoc/>
    /// <remarks>One reference image: the assistant's portrait, encoded into the reference rows.</remarks>
    public VideoFeatures Supports => VideoFeatures.ReferenceImages;

    /// <inheritdoc/>
    /// <remarks>The run folder, its keys and the history size are checked when the pipeline reads them.</remarks>
    public string? RequestRefusal(VideoRequest request, VideoEffectiveSettings settings) =>
        DuoRunInput.Unsupported(request, settings, distilled);

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.None;

    /// <inheritdoc/>
    public bool RefusesUnhonouredPlacements => true;

    /// <inheritdoc/>
    public bool Matches(string familyId) =>
        (distilled ? _distilledIds : _causalIds).Contains(familyId, StringComparer.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public SamplingCapabilities.SamplingSupport SamplingSupportFor(string familyId, ResolvedModelVariant? variant) =>
        SamplingCapabilities.ForVideo(FamilyId);

    /// <summary>Why a catalogued Duo model must be refused before anything is downloaded: the release folder the run would read (the spec's
    /// path, else where the catalog puts its files) holds no <c>realization/backbone</c>, and no download provides it. Null when the folder
    /// holds one, or the spec is not a catalogued Duo model.</summary>
    public static string? BackboneRefusal(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        if (spec.Catalog is not { } entry || (!_causalIds.Contains(entry.Id, StringComparer.OrdinalIgnoreCase)
            && !_distilledIds.Contains(entry.Id, StringComparer.OrdinalIgnoreCase)))
        {
            return null;
        }
        string? path = spec.LocalPath ?? ModelDownloader.PrimaryLocalPath(entry);
        if (path is null)
        {
            return null;
        }
        string backbone = DuoAssets.BackboneFolder(path);
        string merged = Path.Combine(Path.GetDirectoryName(backbone)!, DuoAssets.MergedFolderName);
        return Directory.Exists(backbone) || Directory.Exists(merged)
            ? null
            : $"{entry.Id} reads the MiniMax-H3 Ref2VA backbone (about 66 GB) from '{backbone}', which is not there and no download "
                + "provides it. Put the release's shards there, or name a release folder that holds them with --model-path.";
    }

    /// <inheritdoc/>
    public IVideoRecipePipeline Construct(RecipeContext context) => Build(context, LoadCodecs);

    /// <summary><see cref="Construct"/> with the codec loader given, so tests can run the whole path with small decoders.</summary>
    internal DuoRecipePipeline Build(RecipeContext context, Func<DuoAssets, List<IDisposable>, DuoCodecs> loadCodecs)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(loadCodecs);
        // A text-encoder or VAE placement on another device is reported and run on the primary backend.
        UnhonouredBackends.Refuse(context, "Duo", warn: false);
        if (LoraResolver.Resolve(context.Loras).Count > 0)
        {
            throw new NotSupportedException("Duo does not take a user LoRA; the release's own LoRA is the only one merged.");
        }
        DuoAssets assets = DuoAssets.Resolve(context.CheckpointPath, context.Components, distilled);
        List<IDisposable> loaders = [];
        MiniMaxH3Transformer? transformer = null;
        try
        {
            CheckpointSource backbone = CheckpointSource.OpenShards(assets.BackboneShards);
            loaders.Add(backbone);
            transformer = MiniMaxH3Components.BuildTransformer(backbone, DType.F32, out MiniMaxH3Config config,
                out Dictionary<string, Tensor> weights);
            if (!config.HasAudio || config.UseAdalnCurves)
            {
                throw new NotSupportedException(
                    "Duo needs the full MiniMax-H3 Ref2VA backbone with audio and unpruned adaLN; this checkpoint is a different build.");
            }
            // The codecs are mapped, not uploaded, so they cost nothing here; the plan check below needs their size.
            DuoCodecs codecs = loadCodecs(assets, loaders);
            CheckPlannedRequest(context, config, codecs);
            if (assets.MergedGeometry is { } geometry && geometry != (config.NumAttentionHeads, config.AttentionHeadDim))
            {
                throw new NotSupportedException(
                    $"The merged repack reordered qkv as {geometry.Heads} heads of {geometry.HeadDim}; the model has {config.NumAttentionHeads} of {config.AttentionHeadDim}.");
            }
            // The tables replace every block adaln_proj (13.0B parameters), so those weights leave the dictionary and are never read again.
            Dictionary<string, Tensor> tables = LoadAdalnTables(assets, weights, loaders);
            try
            {
                transformer.UseDuoAdalnTables(tables);
            }
            catch
            {
                foreach (Tensor table in tables.Values)
                {
                    table.Dispose();
                }
                throw;
            }
            foreach (string key in weights.Keys.Where(IsBlockAdalnProj).ToList())
            {
                weights.Remove(key);
            }
            if (assets.Merged)
            {
                Logs.Info($"[DuoRecipe] Reading the {(assets.Quantized ? "int8 quantized" : "merged")} repack in "
                    + $"'{Path.GetDirectoryName(assets.BackboneShards[0])}'; no load-time merge.");
            }
            else
            {
                using DuoLoraSource lora = OpenLora(assets.LoraDirectory);
                // Merged before LoadWeights, since device caches are keyed on the tensor a layer captured.
                DuoMergeOptions options = new() { Heads = config.NumAttentionHeads, HeadDim = config.AttentionHeadDim };
                loaders.AddRange(DuoRepacker.MergeInto(weights, lora, options, line => Logs.Info($"[DuoRecipe] {line}")));
            }
            if (assets.Quantized)
            {
                PrepareQuantized(context, weights, config.NumLayers, loaders);
            }
            else if (weights.FirstOrDefault(w => w.Value.DType == DType.I8).Key is { } packed)
            {
                throw new InvalidDataException(
                    $"'{packed}' is int8, but the folder's manifest does not name 'DuoRepack quantize'; it was changed after the repack.");
            }
            transformer.LoadWeights(weights);

            long weightBytes = 0;
            foreach (Tensor tensor in transformer.EnumerateWeights())
            {
                weightBytes += tensor.DType.ComputeByteCount(tensor.ElementCount);
            }
            if (weightBytes >= HugeDitBytes)
            {
                // Cached casts of a build this size grow without bound. The released DiT without its block adaln_proj is about 40 GB.
                RecipeBackendFlags.DisableCacheWeightCasts(context, "DuoRecipe");
            }
            long residentBytes = weightBytes + MiniMaxH3Recipe.MinimumActivationReserveBytes(config, context.Backend);
            return new DuoRecipePipeline(context.Backend, transformer, config, codecs, residentBytes, loaders, distilled);
        }
        catch
        {
            transformer?.Dispose();
            new CompositeDisposable([.. loaders]).Dispose();
            throw;
        }
    }

    /// <summary>Runs the request and memory checks of a service-bound plan before the merge, so a request that cannot run does not cost
    /// one. <see cref="DuoRecipePipeline.Generate"/> repeats them, since the pipeline is cached.</summary>
    private void CheckPlannedRequest(RecipeContext context, MiniMaxH3Config config, DuoCodecs codecs)
    {
        if (context.VideoPlan?.RequestBinding is null)
        {
            return;
        }
        VideoPlan plan = VideoRequestExecutionBinding.RequirePlannedState(context.VideoPlan);
        VideoRequest planned = plan.EffectiveSettings.Apply(plan.RequestBinding!.Request);
        // A conversation reads no run folder; its history is checked by its own memory plan when it opens.
        if (planned.Extra.ContainsKey(DuoRecipePipeline.ConversationKey))
        {
            return;
        }
        DuoRunInput input = DuoRunInput.Read(planned, plan.EffectiveSettings, config, distilled);
        input.RequireMemory(config, codecs, plan.EffectiveSettings.Width, plan.EffectiveSettings.Height, context.Backend);
    }

    /// <summary>The flow times of this release's sampler (<see cref="DuoRunInput.StageTimes"/>), which the AdaLN tables hold.</summary>
    internal float[] StageTimes => DuoRunInput.StageTimes(distilled);

    /// <summary>The AdaLN tables for <see cref="StageTimes"/>: the release's <c>DuoRepack tables</c> file when it has one (borrowed from its mapping,
    /// which joins <paramref name="loaders"/>), else computed here from the block <c>adaln_proj</c> weights with <see cref="DuoAdalnPrecision.Bf16Reference"/> rounding (read from upstream's
    /// code, not compared against an upstream dump). Computing reads
    /// each block weight once (26 GB from the mapped shards) and holds only the tables (about 1 GB for 51 times, 0.1 GB for 5).</summary>
    /// <exception cref="NotSupportedException">The weights hold no block adaln_proj (a <c>--drop-adaln</c> merge) and there is no table file, or the file
    /// lacks a time of the stage.</exception>
    private Dictionary<string, Tensor> LoadAdalnTables(DuoAssets assets, Dictionary<string, Tensor> weights, List<IDisposable> loaders)
    {
        float[] stage = StageTimes;
        if (assets.AdalnTables is { } file)
        {
            CheckpointSource source = CheckpointSource.Open(file);
            loaders.Add(source);
            IReadOnlyDictionary<string, string> metadata = source.Header.Metadata;
            string precision = metadata.GetValueOrDefault(DuoRepacker.PrecisionMetadata) ?? "unrecorded";
            string backbone = metadata.GetValueOrDefault(DuoRepackManifest.BackboneIdentitySource) ?? "unrecorded";
            if (precision != nameof(DuoAdalnPrecision.Bf16Reference) || backbone != assets.BackboneIdentity)
            {
                throw new NotSupportedException(
                    $"'{file}' holds {precision} tables of backbone {backbone}; this release needs {nameof(DuoAdalnPrecision.Bf16Reference)} tables of "
                    + $"{assets.BackboneIdentity}, as the load-time route computes them. Write it with DuoRepack tables --precision bf16 from this release's backbone.");
            }
            Dictionary<string, Tensor> read = new(source.Weights, StringComparer.Ordinal);
            float[] held = read.TryGetValue(DuoRepacker.AdalnTimesKey, out Tensor? times) && times.DType == DType.F32
                ? times.AsReadOnlySpan<float>().ToArray()
                : throw new InvalidDataException($"'{file}' has no F32 '{DuoRepacker.AdalnTimesKey}'; it is not a DuoRepack tables file.");
            if (DuoRunInput.MissingTime(stage, held) is float missing)
            {
                throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                    $"'{file}' holds no table for time {missing:R} of this release's {stage.Length - 1}-step grid; write it with DuoRepack tables --stage {(distilled ? "distill" : "causal")}."));
            }
            Logs.Info($"[DuoRecipe] AdaLN tables: {held.Length} times from '{file}'.");
            return read;
        }
        if (!weights.ContainsKey("blocks.0.adaln_proj.linear.weight"))
        {
            throw new NotSupportedException(
                $"The weights hold no block adaln_proj (a --drop-adaln merge) and the release has no realization/{DuoAssets.AdalnTablesRelativePath.Replace('\\', '/')}; "
                + $"write it with DuoRepack tables --stage {(distilled ? "distill" : "causal")}.");
        }
        Stopwatch watch = Stopwatch.StartNew();
        Dictionary<string, Tensor> built = DuoAdalnTables.Build(weights, stage, DuoAdalnPrecision.Bf16Reference);
        Logs.Info($"[DuoRecipe] AdaLN tables: {stage.Length} times computed at load in {watch.ElapsedMilliseconds} ms ({nameof(DuoAdalnPrecision.Bf16Reference)} rounding).");
        return built;
    }

    private static bool IsBlockAdalnProj(string key) =>
        key.StartsWith("blocks.", StringComparison.Ordinal) && key.Contains(".adaln_proj.", StringComparison.Ordinal);

    /// <summary>Checks that every block linear of a quantized repack loaded as int8 with its scale folded on, then widens on the host what the
    /// backend cannot hold packed (CUDA keeps the int8 rows; a backend without an int8 path gets BF16). The widened copies join
    /// <paramref name="loaders"/>.</summary>
    /// <exception cref="InvalidDataException">A block linear is not an <c>int8_tensorwise</c> weight with a row scale, or the repack does not hold
    /// the four linears of every block.</exception>
    private static void PrepareQuantized(RecipeContext context, Dictionary<string, Tensor> weights, int layers, List<IDisposable> loaders)
    {
        int int8 = 0;
        foreach ((string key, Tensor weight) in weights)
        {
            if (!DuoQuantizer.IsQuantizedLinear(key, out _))
            {
                continue;
            }
            if (weight.DType != DType.I8 || weight.QuantInfo is not { Format: DuoQuantizer.QuantFormat, RowScale: not null })
            {
                throw new InvalidDataException(
                    $"'{key}' of the quantized repack loaded as {weight.DType} without an {DuoQuantizer.QuantFormat} row scale; the folder is not a "
                    + "DuoRepack quantize output.");
            }
            int8++;
        }
        int expected = DuoQuantizer.BlockLinears.Count * layers;
        if (int8 != expected)
        {
            throw new InvalidDataException($"The quantized repack holds {int8} int8 block linears; {layers} blocks need {expected}.");
        }
        // BF16, the backbone's own dtype, rather than the policy's F16 default, so a widened weight adds no rounding beyond the int8 step.
        QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(weights, context.Backend, DType.BF16);
        loaders.Add(prepared);
        RecipeBackendFlags.DisableCacheWeightCasts(context, "DuoRecipe", onlyWithoutNativeFp8Gemm: true);
        Logs.Info($"[DuoRecipe] Quantized repack: {int8} int8 block linears, {prepared.WidenedCount} widened to BF16 on the host for "
            + $"{context.Backend.Capabilities.Name}.");
    }

    private DuoLoraSource OpenLora(string directory)
    {
        string prefix = distilled ? DistilledFamilyPrefix : CausalFamilyPrefix;
        try
        {
            return DuoLoraSource.FromDcp(directory, prefix);
        }
        catch (InvalidDataException ex)
        {
            throw new InvalidDataException(
                $"'{directory}' did not read as a {(distilled ? "distilled" : "causal")} Duo LoRA ('{prefix}' keys). " + ex.Message, ex);
        }
    }

    private static DuoCodecs LoadCodecs(DuoAssets assets, List<IDisposable> loaders) =>
        LoadCodecs(assets, loaders, MiniMaxH3Recipe.LoadVideoVae, MiniMaxH3Recipe.LoadAudioVae);

    /// <summary><see cref="LoadCodecs(DuoAssets, List{IDisposable})"/> with the two VAE loaders given, so a test can run it on small codecs.
    /// Everything it loads joins <paramref name="loaders"/>, which the pipeline disposes, or <see cref="Build"/> on a failed build.</summary>
    internal static DuoCodecs LoadCodecs(DuoAssets assets, List<IDisposable> loaders,
        Func<string, List<IDisposable>, (MiniMaxH3VideoVaeDecoder Decoder, MiniMaxH3VideoVaeEncoder? Encoder)> loadVideoVae,
        Func<string?, List<IDisposable>, (MiniMaxH3AudioVaeDecoder? Decoder, MiniMaxH3AudioVaeEncoder? Encoder)> loadAudioVae)
    {
        (MiniMaxH3VideoVaeDecoder video, MiniMaxH3VideoVaeEncoder? encoder) = loadVideoVae(assets.VideoVae, loaders);
        loaders.Add(video);
        // The encoder's convolutions hold their own weight copies, so it is owned here like the decoder.
        if (encoder is not null)
        {
            loaders.Add(encoder);
        }
        (MiniMaxH3AudioVaeDecoder? audio, MiniMaxH3AudioVaeEncoder? audioEncoder) = loadAudioVae(assets.AudioVae, loaders);
        audioEncoder?.Dispose();
        ArgumentNullException.ThrowIfNull(audio);
        loaders.Add(audio);
        DuoCodecSpec spec = DuoCodecSpec.Get("duo_5_17");
        // Upstream decodes each audio block on its own, so the stream takes no context and no lookahead.
        return new DuoCodecs(backend => DuoVideoStreamDecoder.ForH3(video, backend),
            backend => DuoAudioStreamDecoder.ForH3(audio, backend, spec, lookaheadSteps: 0, contextSteps: 0),
            video.EnumerateWeights, audio.EnumerateWeights)
        {
            ReferenceEncoder = encoder,
            DecodeBytes = (width, height) => DecodeBytes(video, width, height),
        };
    }

    /// <summary>Device bytes the largest Duo decode of a <paramref name="width"/> x <paramref name="height"/> run holds beside the codec weights:
    /// the video decoder's longest window and the published block's RGB crop. The audio decode runs on its own and is far smaller.</summary>
    internal static long DecodeBytes(MiniMaxH3VideoVaeDecoder video, int width, int height)
    {
        int ratio = video.Config.VaeRatio;
        return video.EstimateDecodeBytes(DuoVideoDecodePlan.MaxWindowLatents, height / ratio, width / ratio)
            + ((long)video.Config.OutChannels * DuoCodecSpec.Get("duo_5_17").Frames * width * height * sizeof(float));
    }
}
