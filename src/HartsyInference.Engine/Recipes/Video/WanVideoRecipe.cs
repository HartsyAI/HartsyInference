using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

using HartsyInference.Engine.Variants;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Wan-Video recipe (Wan-AI, umT5-conditioned text/image-to-video) and the entry point for the whole Wan family: the SwarmUI compat classes <c>wan-22-5b</c> / <c>wan-21-1_3b</c> / <c>wan-21-14b</c> are shared by the plain T2V/I2V backbone and the VACE / Animate / S2V conditioning variants, so — exactly like the extension's <c>WanModelVariants.Detect</c> — this recipe sniffs the checkpoint header and hands off to <see cref="WanVaceRecipe"/>, <see cref="WanAnimateRecipe"/>, or <see cref="WanS2VRecipe"/> when it sees their signature weights. Lifted from the SwarmUI backend's <c>WanVideoLoader</c>: umT5-XXL (<see cref="SideModels.Umt5Xxl"/>), the z=48 Wan2.2 VAE (<see cref="SideModels.Wan22Vae"/>) or z=16 Wan2.1 VAE (<see cref="SideModels.Wan21Vae"/>), and CLIP-ViT-H (<see cref="SideModels.ClipVisionH14"/>) for Wan2.1 I2V.</summary>
public sealed class WanVideoRecipe : IVideoRecipe
{
    /// <summary>Wan2.2 TI2V-5B compat class (z=48 VAE).</summary>
    public const string Wan22_5BCompatClassId = "wan-22-5b";

    /// <summary>Wan2.1 1.3B compat class.</summary>
    public const string Wan21_1_3BCompatClassId = "wan-21-1_3b";

    /// <summary>Wan2.1 / Wan2.2 14B compat class (shared by T2V, CLIP-I2V, VACE, Animate and S2V checkpoints).</summary>
    public const string Wan21_14BCompatClassId = "wan-21-14b";

    /// <summary>Wan's umT5 context length (matches diffusers' 512-token encode).</summary>
    internal const int TokenLength = 512;

    /// <summary>Upstream's <c>wan_shared_cfg.sample_neg_prompt</c> (<c>wan/configs/shared_config.py</c>), used by every Wan family when the caller gives none: Wan2.1/Wan2.2 apply it in text2video, image2video, vace, speech2video and animate alike.</summary>
    internal const string DefaultNegativePrompt =
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
        + "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

    private readonly string _familyId;

    /// <summary>Binds the recipe to one Wan family id. The catalog slug "wan" derives the config from the weights; a compat-class id ("wan-22-5b" / "wan-21-1_3b" / "wan-21-14b") selects the matching preset instead.</summary>
    public WanVideoRecipe(string familyId = "wan")
    {
        _familyId = familyId;
        // The guide states on-screen text for Wan 2.1 only; wan-21-14b also carries 2.2 14B weights, so only the 1.3B id claims it.
        Prompt = new()
        {
            Kind = "video", Encoders = ["t5"], Format = "text", Negative = "separate",
            Supports = familyId is Wan21_1_3BCompatClassId ? ["text-rendering"] : [],
            Guide = "docs/prompting/wan.md",
        };
    }

    /// <inheritdoc/>
    public string Name => _familyId;

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; }

    /// <inheritdoc/>
    /// <remarks>Animate and speech-to-video are not covered by the Wan guide, and the standalone recipes for them say so.</remarks>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        variant is not null && (variant.Is(WanVideoVariants.Animate) || variant.Is(WanVideoVariants.Animate2) || variant.Is(WanVideoVariants.S2V))
            ? new PromptProfile { Kind = Prompt!.Kind }
            : Prompt;


    /// <inheritdoc/>
    /// <remarks>End-frame conditioning is claimed only where it has been checked against real weights: the Wan2.2
    /// TI2V-5B checkpoint (<c>wan-22-5b</c>), whose non-concat path VAE-encodes
    /// <see cref="VideoRequest.VideoEndFrame"/> into a <c>lastFrameLatent</c> exactly like the init image's
    /// <c>firstFrameLatent</c> (<c>WanEndFrameRealWeightTests</c>).
    /// <para><c>wan-21-1_3b</c> shares that code path but no 1.3B checkpoint has been run with it. <c>wan-21-14b</c>
    /// covers T2V and concat-I2V checkpoints alike; the concat path forwards the end frame to
    /// <c>GenerateImageToVideoConcat</c> but nobody has looked at the output, so it is not claimed either. The
    /// generic <c>"wan"</c> catalog slug carries no size at all, so its family-level answer is init image only and
    /// <see cref="SupportsFor"/> adds the end frame back when the file is a TI2V-5B — which is the route the
    /// real-weight test takes.</para></remarks>
    public VideoFeatures Supports =>
        (_familyId is Wan22_5BCompatClassId ? VideoFeatures.InitImage | VideoFeatures.EndFrame : VideoFeatures.InitImage)
        | VideoFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: Wan's tokenizer chain reaches
    /// <c>UMT5XXlTokenizer</c>, which sets no <c>disable_weights</c>, so the weights survive tokenization and
    /// ComfyUI blends them into the encoder OUTPUT. Applied by <c>WanVideoRecipePipeline</c>, which encodes the
    /// empty-prompt baseline in the same batch.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.ComfyBlend;

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => WanVideoVariants.Catalog;

    /// <inheritdoc/>
    /// <remarks>The conditioning variants share Wan's compat classes, so the family-level <see cref="Supports"/> alone
    /// would wrongly refuse (e.g.) a driving video on an Animate checkpoint loaded under <c>wan-21-14b</c>. Under the
    /// generic <c>"wan"</c> slug a TI2V-5B backbone also gains <see cref="VideoFeatures.EndFrame"/>.
    /// <para>Does not tell a <c>wan-21-14b</c> T2V checkpoint from a concat-I2V one, so a T2V-14B still claims the
    /// init image; the concat pipeline refuses a missing init image itself, and the T2V side is unverified.</para></remarks>
    public VideoFeatures SupportsFor(ResolvedModelVariant? variant) => variant?.Id switch
    {
        "vace" => new WanVaceRecipe(_familyId).Supports,
        "animate" => new WanAnimateRecipe().Supports,
        "animate2" => new WanAnimate2Recipe().Supports,
        "s2v" => new WanS2VRecipe().Supports,
        BerniniRecipe.FamilyId => new BerniniRecipe().Supports,
        "ti2v-5b" when _familyId is not (Wan22_5BCompatClassId or Wan21_1_3BCompatClassId or Wan21_14BCompatClassId)
            => Supports | VideoFeatures.EndFrame,
        _ => Supports,
    };

    /// <inheritdoc/>
    /// <remarks>Same reason as <see cref="SupportsFor"/>: a VACE/Animate/S2V checkpoint resolves under
    /// <c>wan-21-14b</c> and would otherwise be handed the plain-Wan defaults.</remarks>
    public VideoDefaults DefaultsFor(ResolvedModelVariant? variant) => variant?.Id switch
    {
        "vace" => new WanVaceRecipe(_familyId).Defaults,
        "animate" => new WanAnimateRecipe().Defaults,
        "animate2" => new WanAnimate2Recipe().Defaults,
        "s2v" => new WanS2VRecipe().Defaults,
        BerniniRecipe.FamilyId => new BerniniRecipe().Defaults,
        "ti2v-5b" => Wan22_5BDefaults,
        "i2v-22-14b" => Wan22I2V14BDefaults,
        _ => Defaults,
    };

    /// <summary>Whether <paramref name="variant"/> is a plain T2V / I2V backbone this recipe builds itself, rather than a
    /// conditioning variant it delegates to that variant's recipe.</summary>
    public static bool IsPlainBackbone(ResolvedModelVariant variant) =>
        variant.Is(WanVideoVariants.Base) || variant.Is(WanVideoVariants.Ti2V5B) || variant.Is(WanVideoVariants.I2V22_14B);

    /// <inheritdoc/>
    /// <remarks>Animate and Animate-2 share <c>wan-21-14b</c> with the solver-owned plain backbone but accept
    /// UniPC/DPM++2M once constructed; Vace and S2V stay solver-owned like the family.</remarks>
    public SamplingCapabilities.SamplingSupport SamplingSupportFor(string familyId, ResolvedModelVariant? variant) => variant?.Id switch
    {
        "animate" => SamplingCapabilities.ForVideo("wan-animate"),
        "animate2" => SamplingCapabilities.ForVideo("wan-animate-2"),
        BerniniRecipe.FamilyId => SamplingCapabilities.ForVideo(BerniniRecipe.FamilyId),
        _ => SamplingCapabilities.ForVideo(_familyId),
    };

    /// <summary>Catalog ids of the Wan 2.2 A14B entries. The generic <c>wan</c> recipe serves them, deriving the 14B config from
    /// the weights, so their <see cref="Name"/> stays <c>wan</c>.</summary>
    internal static readonly string[] A14BCatalogIds = ["wan-22-t2v-a14b", "wan-22-i2v-a14b"];

    /// <inheritdoc/>
    public bool Matches(string familyId) =>
        string.Equals(familyId, _familyId, StringComparison.OrdinalIgnoreCase)
        || (_familyId == "wan" && A14BCatalogIds.Contains(familyId, StringComparer.OrdinalIgnoreCase));

    /// <summary>The defaults for this recipe's compat class: Wan 2.1 and Wan 2.2 5B take core's per-class values, the
    /// generic <c>"wan"</c> slug the values core gives every Wan.</summary>
    public VideoDefaults Defaults => _familyId switch
    {
        Wan21_14BCompatClassId or Wan21_1_3BCompatClassId => Wan21Defaults,
        Wan22_5BCompatClassId => Wan22_5BDefaults,
        _ => FamilyDefaults,
    };

    /// <summary>Wan's sampling settings for an unclassified checkpoint: 50 steps at guidance 5.0, 832x480 ("480p"),
    /// 81 frames @ 24 fps. Steps, guidance and size are upstream's (<c>WanVideoConfig.NumInferenceSteps</c>/<c>GuidanceScale</c>,
    /// the 480p geometry <c>WanVariant_Gpu_E2E</c> verifies); 81 frames and 24 fps are what SwarmUI core runs for every
    /// Wan (<c>WorkflowGeneratorModelSupport.cs</c> Wan latent, <c>WorkflowGenerator.cs</c> <c>Text2VideoFPS</c>).</summary>
    public static VideoDefaults FamilyDefaults { get; } = new VideoDefaults
    {
        Revision = 2, Steps = 50, CfgScale = 5.0f, Width = 832, Height = 480, Frames = 81, Fps = 24,
    };

    /// <summary>Wan 2.1 (14B and 1.3B): CFG 6, 81 frames @ 24 fps, SwarmUI core's <c>wan-21-14b</c> / <c>wan-21-1_3b</c>
    /// branch (<c>WorkflowGenerator.cs</c>; <c>Video Model Support.md</c>: official CFG 6).</summary>
    public static VideoDefaults Wan21Defaults { get; } = FamilyDefaults with { CfgScale = 6.0f };

    /// <summary>Wan 2.2 TI2V 5B: CFG 5, 81 frames @ 22 fps, SwarmUI core's <c>wan-22-5b</c> branch (<c>WorkflowGenerator.cs</c>;
    /// its image-to-video path starts at 49 frames, its text-to-video latent at 81).</summary>
    public static VideoDefaults Wan22_5BDefaults { get; } = FamilyDefaults with { Fps = 22 };

    /// <summary>Wan 2.2 I2V-14B (<see cref="WanVideoVariants.I2V22_14B"/>): CFG 3.5 at 24 fps, SwarmUI core's
    /// <c>wan-2_2-image2video-14b</c> branch (<c>WorkflowGenerator.cs</c>; <c>Video Model Support.md</c>: CFG 3.5), and 81
    /// frames (core's image-to-video branch starts at 49). Revision 3: these checkpoints ran Wan 2.1's CFG 6 at revision 2.</summary>
    public static VideoDefaults Wan22I2V14BDefaults { get; } = FamilyDefaults with { Revision = 3, CfgScale = 3.5f };

    /// <inheritdoc/>
    public VideoConstraints Constraints { get; } = new VideoConstraints { Frames = FrameGrid.StepPlusOne(new WanVideoConfig().VaeTemporalCompression, FrameNormalization.SnapNearest) };

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.CfgParallel
        | MemoryCapabilities.ContextParallel | MemoryCapabilities.ComponentPlacement;

    /// <inheritdoc/>
    /// <remarks>Conditioned variants have their own executors. The concat-I2V loop preloads the complete
    /// active expert and runs both guidance branches on the primary.</remarks>
    public MemoryCapabilities MemorySupportsFor(ResolvedModelVariant? variant, CheckpointHeader? header = null)
    {
        if (DelegateFor(variant) is { } delegated) return delegated.MemorySupports;
        // Wan 2.1 CLIP-I2V is a base variant. Its 36-channel embedding selects the same concat
        // executor as 2.2 I2V, unlike the ordinary 16-channel T2V and 48-channel TI2V checkpoints.
        bool concat = variant?.Is(WanVideoVariants.I2V22_14B) == true
            || _familyId is not (Wan21_1_3BCompatClassId or Wan22_5BCompatClassId)
            && header?.Descriptors.Values.Any(d => IsTopLevel(d.Name, "patch_embedding.weight")
                && d.Shape.Rank == 5 && d.Shape[1] == 36) == true;
        return concat ? MemoryCapabilities.ComponentPlacement : MemorySupports;
    }

    private IVideoRecipe? DelegateFor(ResolvedModelVariant? variant) => variant?.Id switch
    {
        "vace" => new WanVaceRecipe(_familyId),
        "animate" => new WanAnimateRecipe(),
        "animate2" => new WanAnimate2Recipe(),
        "s2v" => new WanS2VRecipe(),
        BerniniRecipe.FamilyId => new BerniniRecipe(),
        _ => null,
    };

    /// <summary>Use the same low-noise file for the admission header, cache key and eventual load.</summary>
    internal static string ResolveSwapPath(string path) => File.Exists(path) ? Path.GetFullPath(path)
        : ModelFileLocator.Require(path, "Video swap model", "Stable-Diffusion", "diffusion_models", "unet");

    /// <summary>WanVideoPipeline.SwapToExpert preloads one complete expert at a time. A second
    /// transformer disables block streaming and both replicated forwards.</summary>
    internal static MemoryCapabilities ForExpertSwap(MemoryCapabilities capabilities, VideoRequest? request) =>
        string.IsNullOrWhiteSpace(request?.VideoSwapModel) ? capabilities
            : capabilities & ~(MemoryCapabilities.BlockStreaming | MemoryCapabilities.CfgParallel | MemoryCapabilities.ContextParallel);

    /// <summary>Mirror RunDenoise's replica eligibility, including a low-noise model from the catalog.</summary>
    internal static PlacementConfig EffectivePlacement(PlacementConfig placement, MemoryCapabilities capabilities,
        VideoRequest? request, int frames, bool stepCacheActive = false)
    {
        if (placement.IsSingle) return placement;
        capabilities = ForExpertSwap(capabilities, request);
        bool components = capabilities.HasFlag(MemoryCapabilities.ComponentPlacement);
        bool cfg = capabilities.HasFlag(MemoryCapabilities.CfgParallel);
        bool context = !stepCacheActive && capabilities.HasFlag(MemoryCapabilities.ContextParallel)
            && placement.ContextParallelDevices.Count == 2 && frames > new WanVideoConfig().VaeTemporalCompression;
        return placement with
        {
            TextEncoderDevice = components ? placement.TextEncoderDevice : null,
            VaeDevice = components ? placement.VaeDevice : null,
            CfgParallelDevice = cfg ? placement.CfgParallelDevice : null,
            ContextParallelDevices = context ? placement.ContextParallelDevices : [],
        };
    }

    /// <inheritdoc/>
    /// <remarks>Reads the DiT width and the VAE's latent width off <c>patch_embedding.weight</c> and the output head —
    /// the two tensors every Wan layout (single file, ComfyUI-prefixed, diffusers) names the same way at the end of the
    /// key — and charges the pipeline's own denoise and decode formulas
    /// (<see cref="WanVideoPipeline.WanActivationReserveBytes"/>, <see cref="WanVideoPipeline.WanDecodeReserveBytes"/>).
    /// The VACE / Animate / S2V variants share the backbone and are sized by the same terms. Returns null for a header
    /// it cannot read those shapes from, so the estimate falls back to the generic allowance instead of guessing.</remarks>
    public Planning.Memory.RecipeMemoryModel? DescribeMemory(CheckpointHeader header)
    {
        ArgumentNullException.ThrowIfNull(header);
        SafeTensorDescriptor? patch = header.Descriptors.Values.FirstOrDefault(d =>
            IsTopLevel(d.Name, "patch_embedding.weight") && d.Shape.Rank == 5);
        if (patch is null)
        {
            return null;
        }
        int innerDim = (int)patch.Shape[0];
        (int T, int H, int W) patchSize = ((int)patch.Shape[2], (int)patch.Shape[3], (int)patch.Shape[4]);
        int patchVolume = patchSize.T * patchSize.H * patchSize.W;
        // The model's own output head, never a block's: VACE blocks carry a proj_out of their own.
        SafeTensorDescriptor? head = header.Descriptors.Values.FirstOrDefault(d =>
            IsTopLevel(d.Name, "head.head.weight") || IsTopLevel(d.Name, "proj_out.weight"));
        int latentChannels = head is not null && patchVolume > 0
            ? (int)(head.Shape[0] / patchVolume)
            : (int)patch.Shape[1];
        // The same rule WanConfigDetector and ConstructBase apply: the z=48 Wan2.2 VAE compresses 16x, z=16 compresses 8x.
        bool isWan21 = latentChannels < 48;
        int spatial = isWan21 ? 8 : 16;
        int temporal = new WanVideoConfig().VaeTemporalCompression;
        // The 36-channel backbone always encodes a conditioning clip. Animate-2 can have exactly
        // these same shapes, so apply the normal variant rules before pricing the plain I2V route.
        bool plain = IsPlainBackbone(ModelVariantResolver.Classify(WanVideoVariants.Catalog, new CheckpointProbe(
                header.Descriptors.Keys.ToHashSet(StringComparer.Ordinal),
                header.Descriptors.ToDictionary(static p => p.Key, static p => p.Value.Shape, StringComparer.Ordinal),
                header.Metadata, []), []));
        bool concat = plain && patch.Shape[1] == 36 && _familyId is not (Wan21_1_3BCompatClassId or Wan22_5BCompatClassId);
        int multiple = VideoRecipeUtils.PatchAlignedMultiple(spatial, patchSize);
        return new Planning.Memory.RecipeMemoryModel
        {
            ResolveGeometry = plain && multiple > 0 ? request => ResolveGrid(request, multiple) : null,
            RetainDenoiser = Planning.Memory.RecipeMemoryAdmission.RequiresDenoiserRetention,
            DenoiserActivationBytes = request => ActivationBytes(request, temporal, spatial, innerDim, patchSize),
            VaeActivationBytes = request =>
                WanVideoPipeline.WanVaeReserveBytes(Math.Max(1, request.Frames ?? 1), request.Width, request.Height, concat),
            TextEncoder = SideModelSet.Of(SideModels.Umt5Xxl),
            Vae = isWan21 ? SideModels.Wan21Vae : SideModels.Wan22Vae,
        };
    }

    /// <summary>Both the initial placement and the generation claim use the executor's patch-aligned image grid.</summary>
    internal static Planning.Memory.MemoryEstimateRequest ResolveGrid(Planning.Memory.MemoryEstimateRequest request, int multiple)
    {
        (int width, int height) = request.VideoInput is { } image
            ? VideoRecipeUtils.ResolveI2VResolution(image.Resolution, request.Width, request.Height, image.Width, image.Height, multiple)
            : (VideoRecipeUtils.SnapToMultiple(request.Width, multiple), VideoRecipeUtils.SnapToMultiple(request.Height, multiple));
        return request with { Width = width, Height = height };
    }

    /// <summary>Use the same F32 allowance for the checkpoint forecast and actual prepared resolution.</summary>
    internal static long ActivationBytes(Planning.Memory.MemoryEstimateRequest request, int temporal, int spatial,
        int innerDim, (int T, int H, int W) patchSize) =>
        WanVideoPipeline.WanActivationReserveBytes((Math.Max(1, request.Frames ?? 1) - 1) / temporal + 1,
            Math.Max(1, request.Height / spatial), Math.Max(1, request.Width / spatial), innerDim, patchSize, sizeof(float));

    /// <summary>Whether <paramref name="key"/> is <paramref name="leaf"/> at the model's top level, under any container
    /// prefix (<c>model.diffusion_model.</c>, <c>transformer.</c>) but not inside a block or a sibling module.</summary>
    private static bool IsTopLevel(string key, string leaf)
    {
        if (key == leaf)
        {
            return true;
        }
        if (!key.EndsWith("." + leaf, StringComparison.Ordinal))
        {
            return false;
        }
        string container = key[..^(leaf.Length + 1)];
        return !container.Contains("blocks", StringComparison.Ordinal);
    }

    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        // TODO(E-IMG-4/5): VideoRequest.Components overrides for the umT5 / VAE / CLIP-Vision picks are deferred.
        ResolvedModelVariant variant = context.ResolveVariant(WanVideoVariants.Catalog);
        if (!IsPlainBackbone(variant))
        {
            if (context.VideoSwapModelPath is not null && !variant.Is(WanVideoVariants.Bernini))
            {
                throw new NotSupportedException(
                    $"Video Swap Model is only supported on plain Wan T2V/I2V checkpoints — the loaded checkpoint is a {variant.Variant.DisplayName} variant.");
            }
            Logs.Info($"[WanVideoRecipe] Checkpoint is a {variant.Variant.DisplayName} variant — delegating to its recipe.");
            IVideoRecipe delegated = DelegateFor(variant) ?? throw new InvalidOperationException($"Unhandled Wan variant '{variant.Id}'.");
            return delegated.Construct(context);
        }
        return ConstructBase(context, _familyId);
    }

    /// <summary>Builds the plain T2V / I2V / TI2V pipeline. <paramref name="familyId"/> selects the config preset when it is one of the three Wan compat classes; otherwise the config is derived from the converted weights.</summary>
    /// <param name="inContext">Builds the pipeline for Bernini-R, whose weights are a plain T2V backbone's.</param>
    internal IVideoRecipePipeline ConstructBase(RecipeContext context, string? familyId, bool inContext = false)
    {
        string umt5Path = ModelDownloader.EnsureSideModelAsync(SideModels.Umt5Xxl, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        // Side-model loaders and the checkpoint share one bag: the container is format-agnostic, so what it hands
        // back is an IDisposable rather than a SafeTensorsLoader.
        List<IDisposable> loaders = new List<IDisposable>();
        MergedLoraStack? loraStack = null;
        try
        {
            // One container for either format: a Wan GGUF is a repack of this same file and keeps its tensor names,
            // so nothing below needs to know which one arrived.
            CheckpointOpenOptions ditOptions = CheckpointOpenOptions.ForResidentNvfp4(context.TransformerBackends);
            CheckpointSource source = CheckpointSource.Open(context.CheckpointPath, ditOptions);
            loaders.Add(source);
            WanVideoCheckpointConverter.ConvertedWeights conv =
                WanVideoCheckpointConverter.Convert(source.Weights, source.Header.Metadata);
            if (conv.Transformer.Count == 0)
            {
                throw new InvalidOperationException($"Wan checkpoint '{context.CheckpointPath}' has no recognized transformer weights after conversion.");
            }
            // Any quant this backend has no packed-weight kernel for widens here rather than failing inside the
            // first GEMM, minutes into a generation. Tracked immediately so a failure further down frees the
            // widened copies rather than leaving them to the finalizer.
            loaders.Add(QuantizedWeightPolicy.PrepareForBackends(conv.Transformer, context.TransformerBackends));
            bool isClipI2V = conv.Transformer.ContainsKey("condition_embedder.image_embedder.norm1.weight");
            int inChannels = conv.Transformer.TryGetValue("patch_embedding.weight", out Tensor? patchEmbed) ? (int)patchEmbed.Shape[1] : 0;
            WanVideoConfig config = ResolveConfig(familyId, isClipI2V, inChannels, conv.Transformer);
            bool isWan21 = config.VaeLatentChannels < 48;
            string mode = isClipI2V ? "CLIP-I2V" : config.InChannels > config.VaeLatentChannels ? "concat-I2V" : "T2V/TI2V";
            Logs.Info($"[WanVideoRecipe] Converted {conv.Transformer.Count} transformer keys ({mode}, in {inChannels}, inner {config.InnerDim}).");

            // Wan 2.2 A14B dual-expert pair: the boundary is resolved BEFORE the transformers are built (both share
            // the config). WanVideoPipeline.SwapToExpert keeps GPU residency sequential — one expert on-device at a
            // time — and already declares CFG-parallel incompatible with a logged fallback.
            WanVideoTransformer? transformer2 = null;
            if (inContext) BerniniRequestRules.RequireBothExperts(config.InnerDim, context.CheckpointPath, context.VideoSwapModelPath);
            if (context.VideoSwapModelPath is not null)
            {
                bool isConcatI2V = !isClipI2V && config.InChannels > config.VaeLatentChannels;
                config = config with { BoundaryRatio = ResolveBoundary(context.VideoSwapPercent, config, isConcatI2V) };
            }

            // Merge BEFORE LoadWeights, not after: the merge swaps dictionary entries, and device caches are
            // identity-keyed, so a tensor already captured by a layer would keep serving its stale copy
            // (same ordering constraint as MiniMaxH3Recipe/Sd3Recipe's LoRA merges). One resolved stack is reused
            // for the low-noise expert below (when a MoE pair is configured) rather than re-loading the LoRA file
            // a second time — Wan 2.2's dual-expert split shares one LoRA selection across both experts.
            loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = conv.Transformer },
                "WanVideoRecipe");

            WanVideoTransformer transformer = new WanVideoTransformer(config);
            transformer.LoadWeights(conv.Transformer);

            if (context.VideoSwapModelPath is not null)
            {
                string swapPath = ResolveSwapPath(context.VideoSwapModelPath);
                RequireFittingExpert(swapPath, inContext);
                Logs.Info($"[WanVideoRecipe] Loading Wan low-noise expert: {swapPath} (boundary {config.BoundaryRatio:0.###}).");
                CheckpointSource lowSource = CheckpointSource.Open(swapPath, ditOptions);
                loaders.Add(lowSource);
                WanVideoCheckpointConverter.ConvertedWeights convLow =
                    WanVideoCheckpointConverter.Convert(lowSource.Weights, lowSource.Header.Metadata);
                if (convLow.Transformer.Count == 0)
                {
                    throw new InvalidOperationException($"Wan low-noise expert '{swapPath}' has no recognized transformer weights after conversion.");
                }
                loaders.Add(QuantizedWeightPolicy.PrepareForBackends(convLow.Transformer, context.TransformerBackends));
                WanVideoConfig lowConfig = WanConfigDetector.Detect(convLow.Transformer);
                if (lowConfig.InnerDim != config.InnerDim || lowConfig.NumLayers != config.NumLayers)
                {
                    throw new InvalidOperationException(
                        $"Wan low-noise expert '{swapPath}' does not architecturally match the base checkpoint "
                        + $"(inner {lowConfig.InnerDim} vs {config.InnerDim}, layers {lowConfig.NumLayers} vs {config.NumLayers}) — "
                        + "an A14B expert pair must be two builds of the same architecture.");
                }
                // Same LoRA selection, merged into the low-noise expert's own weight dict — same pre-LoadWeights
                // ordering constraint as the primary expert above.
                loraStack?.ApplyTo(convLow.Transformer, HartsyInference.ModelAssets.Lora.LoraTarget.Transformer, context.Backend);

                transformer2 = new WanVideoTransformer(config);
                transformer2.LoadWeights(convLow.Transformer);
            }

            string vaePath = ModelDownloader.EnsureSideModelAsync(isWan21 ? SideModels.Wan21Vae : SideModels.Wan22Vae, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            (IWanVaeDecoder vaeDecoder, IWanVaeEncoder vaeEncoder) = VideoRecipeUtils.LoadWanVae(vaePath, isWan21, loaders,
                VaePrecisionHelper.PreferredVaeDtype(context.VaeBackendOrDefault),
                inContext ? VaePrecisionHelper.PreferredVaeDtype(context.VaeBackendOrDefault) : null);

            ClipVisionEncoder? clipVision = null;
            if (isClipI2V)
            {
                string clipPath = ModelDownloader.EnsureSideModelAsync(SideModels.ClipVisionH14, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                SafeTensorsLoader clipLoader = new SafeTensorsLoader();
                clipLoader.Load(clipPath);
                loaders.Add(clipLoader);
                clipVision = new ClipVisionEncoder(ClipVisionEncoderConfig.ViTH14);
                clipVision.LoadWeights(clipLoader.GetAllTensors());
                Logs.Info("[WanVideoRecipe] CLIP-ViT-H image encoder resolved as side model (Wan2.1 I2V).");
            }

            (T5TextEncoder umt5, T5Tokenizer tokenizer) = VideoRecipeUtils.LoadUmt5(umt5Path, loaders);

            WanVideoPipeline pipeline = new WanVideoPipeline(context.Backend, transformer, vaeDecoder, config, vaeEncoder, transformer2)
            {
                CfgParallelBackend = context.CfgParallelBackend,
                CpBackends = context.CpBackends,
                VaeBackend = context.VaeBackendOrDefault,
            };
            Logs.Info($"[WanVideoRecipe] Wan ready ({mode}{(transformer2 is not null ? ", MoE expert pair" : "")}).");
            return new WanVideoRecipePipeline(context.Backend, context.TextEncoderBackendOrDefault, context.VaeBackendOrDefault,
                pipeline, config, isClipI2V, tokenizer, umt5, transformer, vaeEncoder, clipVision, loaders, transformer2, loraStack) { InContext = inContext };
        }
        catch (Exception ex)
        {
            Logs.Error("[WanVideoRecipe] Construction failed.", ex);
            loraStack?.Dispose();
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>Resolves the MoE timestep boundary. Null <paramref name="percent"/> → the preset's own boundary when it has one, else Wan 2.2's official 0.875 (T2V) / 0.9 (I2V). An explicit p — the fraction of steps given to the low-noise expert — warps through the shifted flow schedule (<c>boundary = s·p/(1+(s−1)·p)</c>, the same warp the UniPC sigmas use; p=0.5 at shift 8 ≈ 0.889). The warp needs <see cref="WanVideoConfig.FlowShift"/>, which only the engine knows — transports must pass the raw fraction, never a pre-warped boundary.</summary>
    internal static float ResolveBoundary(double? percent, WanVideoConfig config, bool isConcatI2V)
    {
        if (percent is null)
        {
            return config.BoundaryRatio > 0f ? config.BoundaryRatio : isConcatI2V ? 0.9f : 0.875f;
        }
        float shift = config.FlowShift > 0f ? config.FlowShift : 8f;
        float frac = Math.Clamp((float)percent.Value, 0.01f, 0.99f);
        return shift * frac / (1f + (shift - 1f) * frac);
    }

    /// <summary>Refuses a low-noise file of another Wan variant than the pair it is given for.</summary>
    /// <param name="inContext">The pair is Bernini-R's, whose low-noise file must be its own.</param>
    internal static void RequireFittingExpert(string lowNoisePath, bool inContext)
    {
        ResolvedModelVariant variant = ModelVariantResolver.Resolve(WanVideoVariants.Catalog, new ModelVariantEvidence(lowNoisePath, []));
        bool fits = inContext ? variant.Is(WanVideoVariants.Bernini) : variant.Is(WanVideoVariants.Base) || variant.Is(WanVideoVariants.I2V22_14B);
        if (!fits)
            throw new NotSupportedException(
                $"Wan low-noise expert '{lowNoisePath}' is a {variant.Variant.DisplayName} variant — {(inContext ? "Bernini-R's pair needs its own low-noise file" : "the Wan 2.2 expert pair needs plain T2V/I2V checkpoints")}.");
    }

    /// <summary>Maps a Wan compat class (+ the DiT's CLIP-image-embedder presence and patch-embed in_channels) to the engine config preset; falls back to the weight-derived <see cref="WanConfigDetector"/> when the caller supplied the coarse catalog slug rather than a compat class.</summary>
    private static WanVideoConfig ResolveConfig(string? familyId, bool isClipI2V, int inChannels, IReadOnlyDictionary<string, Tensor> weights)
    {
        if (string.Equals(familyId, Wan21_1_3BCompatClassId, StringComparison.OrdinalIgnoreCase))
        {
            return WanVideoConfig.T2V_1_3B;
        }
        if (string.Equals(familyId, Wan21_14BCompatClassId, StringComparison.OrdinalIgnoreCase))
        {
            return inChannels == 36 ? (isClipI2V ? WanVideoConfig.I2V_14B_480p : WanVideoConfig.I2V_A14B) : WanVideoConfig.T2V_14B;
        }
        if (string.Equals(familyId, Wan22_5BCompatClassId, StringComparison.OrdinalIgnoreCase))
        {
            return WanVideoConfig.Ti2V5B;
        }
        WanVideoConfig detected = WanConfigDetector.Detect(weights);
        Logs.Info($"[WanVideoRecipe] Weight-derived config: {WanConfigDetector.Describe(detected)}");
        return detected;
    }
}
