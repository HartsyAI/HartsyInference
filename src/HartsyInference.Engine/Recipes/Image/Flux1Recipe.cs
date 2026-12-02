using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Flux.1 recipe (BFL 12B single-stream DiT, flow matching, Dev with distilled guidance or Schnell distilled 1-4 step). Lifted from the SwarmUI backend's <c>FluxLoader</c>: the checkpoint is loaded all-in-one via <see cref="FluxCheckpointConverter"/>; any component the file omits (a Comfy transformer-only <c>diffusion_models</c> layout) is resolved from the canonical side models — CLIP-L (<see cref="SideModels.ClipL"/>), T5-XXL (<see cref="SideModels.T5XxlEnconly"/>), Flux VAE (<see cref="SideModels.FluxAe"/>). Constructs and drives the text-to-image core through <see cref="Flux1RecipePipeline"/>.</summary>
public sealed class Flux1Recipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "flux1";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["clip", "t5"], Format = "text", Negative = "none",
        Supports = ["regions", "text-rendering"], Guide = "docs/prompting/flux-1.md",
    };

    /// <inheritdoc/>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        variant is not null && variant.Is(Flux1Variants.OneReward) ? Prompt!.ArchitectureOnly() : Prompt;

    /// <inheritdoc/>
    /// <remarks>Wiring the VAE encoder also makes FLUX.1 Fill reachable: <see cref="FluxPipeline"/> requires a mask for
    /// checkpoints whose <c>x_embedder</c> is ≥384 channels, which could never arrive while img2img was unmapped.
    /// IpAdapter here means the image-PROMPT slot (FLUX.1 Redux via <c>redux.stylemodel</c>) — a real IP-Adapter
    /// checkpoint (<c>ipadapter.model</c>) stays SD15/SDXL-only and is refused in the recipe pipeline.</remarks>
    public ImageFeatures Supports =>
        ImageFeatures.Lora | ImageFeatures.ControlNet | ImageFeatures.VariationSeed
        | ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.IpAdapter | ImageFeatures.Regional | ImageFeatures.SeamlessTiling | ImageFeatures.Refiner;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: <c>supported_models.py:771</c> →
    /// <c>flux.FluxTokenizer</c> = clip_l + <c>T5XXLTokenizer</c>, neither of which disables weights. Only the T5
    /// arm is blendable here: CLIP-L contributes its POOLED vector and its hidden states are discarded, and
    /// ComfyUI's blend rewrites hidden states only — so wiring the CLIP arm would be a no-op.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.ComfyBlend;

    /// <inheritdoc/>
    /// <remarks>Matches the Fill catalog ids as well: the registry resolves a catalog entry by its id, and Fill transformers
    /// (FLUX.1 Fill and its OneReward fine-tune) run through this recipe.</remarks>
    public bool Matches(string familyId) =>
        string.Equals(familyId, "flux1", StringComparison.OrdinalIgnoreCase)
        || FillCatalogIds.Contains(familyId, StringComparer.OrdinalIgnoreCase);

    /// <summary>The catalog ids of the Fill transformers this recipe runs.</summary>
    internal static readonly string[] FillCatalogIds = ["flux1-fill", "onereward-fill", "onereward-fill-fp8"];

    /// <summary>The distilled guidance of the Dev family.</summary>
    internal const float DevGuidance = 3.5f;

    /// <summary>The OneReward fine-tune's reference distilled guidance, from ComfyUI's OneReward template.</summary>
    internal const float OneRewardGuidance = 30f;

    /// <summary>Whether a catalog id runs a Fill transformer, whose masks regenerate the masked area.</summary>
    public static bool IsFillCatalogId(string? catalogId) =>
        catalogId is not null && FillCatalogIds.Contains(catalogId, StringComparer.OrdinalIgnoreCase);

    /// <summary>The distilled guidance a checkpoint of <paramref name="variant"/> runs at unless the request names one.</summary>
    internal static float DistilledGuidanceFor(ModelVariant? variant) =>
        variant?.Id == Flux1Variants.OneReward.Id ? OneRewardGuidance : DevGuidance;

    /// <summary>Flux.1 Dev's official sampling settings: 28 steps at distilled guidance 3.5, 1024x1024; a Schnell checkpoint narrows this to 4 steps via <see cref="DefaultsFor"/>.</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 28, CfgScale = 3.5f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <summary>Flux.1 Schnell's official sampling settings: 4 steps, guidance-free by distillation, so CFG 1 (SwarmUI <c>Model Support.md</c>, Flux; Flux Guidance does not apply to Schnell).</summary>
    public static ImageDefaults SchnellDefaults { get; } = new ImageDefaults { Revision = 2, Steps = 4, CfgScale = 1.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => Flux1Variants.Catalog;

    /// <inheritdoc/>
    public ImageDefaults DefaultsFor(ResolvedModelVariant? variant) =>
        variant is not null && variant.Is(Flux1Variants.Schnell) ? SchnellDefaults : FamilyDefaults;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.DitSharding | MemoryCapabilities.CfgParallel | MemoryCapabilities.ComponentPlacement;

    public IRecipePipeline Construct(RecipeContext context)
    {
        // TODO(E-IMG-4/5): split-file inputs, and honoring user CLIP-L/T5/VAE overrides from
        // ImageRequest.Components (the SwarmUI loader read T2IParamTypes.ClipLModel/T5XXLModel/VAE), are not yet
        // wired — this takes the all-in-one path with canonical side-model fallback for any missing component.
        // TODO(E-IMG-4/5): FLUX.1 Tools (Canny/Depth/Fill), Kontext, Redux, ControlNet, img2img/inpaint deferred —
        // this ports the vanilla Dev/Schnell text-to-image core only.
        List<IDisposable> loaders = new List<IDisposable>();
        MergedLoraStack? loraStack = null;
        try
        {
            // One container for either format: a Flux.1 GGUF is a repack of the same BFL file and keeps its bare
            // key names, so nothing below needs to know which one arrived. Quantized tensors stay packed and
            // dequantize transiently per GEMM.
            CheckpointSource source = CheckpointSource.Open(context.CheckpointPath,
                CheckpointOpenOptions.ForResidentNvfp4(context.TransformerBackends));
            loaders.Add(source);
            FluxCheckpointConverter.ConvertedWeights converted = FluxCheckpointConverter.Convert(source.Weights);
            Dictionary<string, Tensor> transformerWeights = converted.Transformer;
            if (transformerWeights.Count == 0)
            {
                throw new InvalidOperationException("Flux.1: this checkpoint contains no transformer weights — not a Flux diffusion model.");
            }

            Dictionary<string, Tensor> clipLWeights = converted.ClipL;
            Dictionary<string, Tensor> t5Weights = converted.T5;
            Dictionary<string, Tensor> vaeWeights = converted.Vae;

            if (clipLWeights.Count == 0)
            {
                string clipLPath = ModelDownloader.EnsureSideModelAsync(SideModels.ClipL, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                SafeTensorsLoader clipLLoader = new SafeTensorsLoader();
                clipLLoader.Load(clipLPath);
                loaders.Add(clipLLoader);
                clipLWeights = LoaderClipUtils.StripClipPrefix(clipLLoader.GetAllTensors(), "clip_l", 0);
                Logs.Info("[Flux1Recipe] CLIP-L resolved as side model.");
            }
            if (t5Weights.Count == 0)
            {
                string t5Path = ModelDownloader.EnsureSideModelAsync(SideModels.T5XxlEnconly, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                SafeTensorsLoader t5Loader = new SafeTensorsLoader();
                t5Loader.Load(t5Path);
                loaders.Add(t5Loader);
                t5Weights = LoaderPrefixUtils.StripT5XxlPrefix(t5Loader.GetAllTensors());
                Logs.Info("[Flux1Recipe] T5-XXL resolved as side model.");
            }
            if (vaeWeights.Count == 0)
            {
                string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.FluxAe, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                (vaeWeights, SafeTensorsLoader vaeLoader) = LoaderVaeUtils.LoadFluxVaeF32(vaePath);
                loaders.Add(vaeLoader);
                Logs.Info("[Flux1Recipe] Flux VAE resolved as side model.");
            }
            if (clipLWeights.Count == 0 || t5Weights.Count == 0 || vaeWeights.Count == 0)
            {
                throw new InvalidOperationException("Flux.1: could not assemble CLIP-L / T5-XXL / VAE components for this checkpoint.");
            }

            (int doubleBlocks, int singleBlocks, bool hasGuidance) = FluxCheckpointConverter.DetectArchitecture(transformerWeights);
            FluxConfig config = hasGuidance ? FluxConfig.Dev : FluxConfig.Schnell;
            Logs.Info($"[Flux1Recipe] Architecture: {doubleBlocks} double, {singleBlocks} single, guidance={hasGuidance} ({(hasGuidance ? "Dev" : "Schnell")}).");

            // An fp8 Linear that casts to F16/BF16 on first use caches that cast by default. The cache roughly doubles
            // VRAM per fp8 tensor and OOMs a 12 GB card partway through Flux text encoding, so keep the weights
            // fp8-resident with a transient per-GEMM dequant instead. The DiT casts on every card unless
            // numerics.fp8Native=true (see FluxTransformer.LoadWeights), so the cache stays on only for that native
            // path, where the DiT casts nothing and the T5 (F32) casts transiently. Applied to EVERY placement backend:
            // with the T5 on its own device, that device's backend needs the same flag or it re-inflates the fp8 encoder
            // there.
            bool ditCastsFp8 = EngineKnobs.Fp8Native.Value != true;
            if (HasFp8Weights(transformerWeights) || HasFp8Weights(clipLWeights) || HasFp8Weights(t5Weights))
            {
                RecipeBackendFlags.DisableCacheWeightCasts(context, "Flux1Recipe", onlyWithoutNativeFp8Gemm: !ditCastsFp8);
            }

            // Any quant this backend has no packed-weight kernel for widens here rather than failing inside the
            // first GEMM, minutes into a generation. Tracked immediately — in place of the source it wraps, so a
            // failure further down frees the widened copies rather than leaving them to the finalizer.
            QuantizedWeightPolicy.PreparedWeights prepared =
                QuantizedWeightPolicy.PrepareForBackends(transformerWeights, context.TransformerBackends);
            loaders[0] = new CompositeDisposable(source, prepared);

            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = transformerWeights, ClipL = clipLWeights },
                "Flux1Recipe");

            FluxTransformer transformer = new FluxTransformer(config);
            transformer.LoadWeights(transformerWeights);

            // DiT sharding split point — byte-weighted: Flux's 19 double blocks are ~2× its 38 single blocks,
            // so a count-proportional split would misallocate by GBs. Computed post-load (needs live free VRAM).
            int ditShardSplitBlock = 0;
            if (context.DitShardBackend is not null)
            {
                ditShardSplitBlock = DitShardPlanner.SplitBlockByBytes(
                    context.Backend, context.DitShardBackend, transformer.BlockCount,
                    transformer.EnumerateBlockRangeWeights, transformer.EnumerateSharedWeights());
                Logs.Info($"[Flux1Recipe] DiT sharding enabled: blocks [0,{ditShardSplitBlock}) on the primary "
                    + $"backend, [{ditShardSplitBlock},{transformer.BlockCount}) on the shard backend (v1 plain path; "
                    + "ControlNet/Kontext/inpaint/regional generations fall back to unsharded).");
            }

            ClipTextEncoder clipL = new ClipTextEncoder(ClipTextEncoderConfig.SdxlClipL);
            clipL.LoadWeights(clipLWeights, prefix: "text_model");

            T5TextEncoder t5 = new T5TextEncoder(T5TextEncoderConfig.Xxl);
            t5.LoadWeights(t5Weights);

            // BF16 on Ampere+ (F32-equivalent range, halves the full-res decode workspace), F32 otherwise —
            // the SDXL-VAE precision policy; LoadFluxVaeF32 force-upcasts to F32, this recovers BF16 where safe.
            vaeWeights = VaePrecisionHelper.CastVaeWeights(vaeWeights, VaePrecisionHelper.PreferredVaeDtype(context.Backend));
            VaeDecoder vae = new VaeDecoder(VaeConfig.Flux);
            vae.LoadWeights(vaeWeights);

                        VaeEncoder? vaeEncoder = LoaderVaeUtils.TryBuildEncoder(VaeConfig.Flux, vaeWeights, "Flux1Recipe");
            FluxPipeline pipeline = new FluxPipeline(context.Backend, clipL, t5, transformer, vae, vaeEncoder, config)
            {
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
                // Was missing until 2026-08-04 — the pipeline's CFG-parallel path existed but the recipe never
                // forwarded the backend, so a configured CfgParallelDevice silently did nothing for Flux
                // (caught by FluxCfgParallelFallbackTests asserting a [CfgParallel] decision is always logged).
                CfgParallelBackend = context.CfgParallelBackend,
                DitShardBackend = context.DitShardBackend,
                DitShardSplitBlock = ditShardSplitBlock,
            };
            ClipTokenizer clipTok = new ClipTokenizer();
            T5Tokenizer t5Tok = new T5Tokenizer(maxLength: hasGuidance ? 512 : 256);
            Logs.Info($"[Flux1Recipe] Flux.1 ready (Dev={hasGuidance}).");
            return new Flux1RecipePipeline(pipeline, clipTok, t5Tok, hasGuidance, loaders, loraStack, context.Backend,
                devGuidance: DistilledGuidanceFor(context.ResolveVariant(Flux1Variants.Catalog).Variant));
        }
        catch (Exception ex)
        {
            Logs.Error("[Flux1Recipe] Construction failed.", ex);
            loraStack?.Dispose();
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>True if any tensor is still raw FP8 (E4M3/E5M2) — i.e. not pre-dequantized by the converter's scaled-fp8 handling.</summary>
    private static bool HasFp8Weights(Dictionary<string, Tensor> weights)
    {
        foreach (Tensor tensor in weights.Values)
        {
            if (tensor.DType.IsFp8)
            {
                return true;
            }
        }
        return false;
    }
}
