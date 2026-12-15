using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.Tokenizers;

using HartsyInference.Engine.Features;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Ideogram 4 recipe (ideogram-oss/ideogram4, 9.3B): a Qwen3-VL-8B language tower (13-layer hidden-state tap) feeding TWO 9.3B single-stream DiTs — the picked checkpoint is the conditional one, its unconditional companion (<see cref="SideModels.Ideogram4Unconditional"/>) runs the asymmetric-CFG branch — decoded by the Flux.2 VAE (<see cref="SideModels.Flux2Vae"/>). Lifted from the SwarmUI backend's <c>Ideogram4Loader</c>, including its free-VRAM gate (both DiTs stay resident for the whole denoise loop). Constructs and drives through <see cref="Ideogram4RecipePipeline"/>. Weights are under a NON-COMMERCIAL license.</summary>
/// <remarks>Ideogram 4.6 dev is the second variant (<see cref="Ideogram4Variants.V46"/>): one transformer, 12 steps without guidance, and reference image editing. Its weights are gated and under the Ideogram 4.6 Non-Commercial licence, which also bars offering the model to others as an API or hosted service without a separate agreement.</remarks>
public sealed class Ideogram4Recipe : IArchitectureRecipe
{
    /// <summary>Free VRAM to hold the transformers resident: with nvfp4→fp8 dequant each 9.3B DiT is ~9.3 GB, and per-step activation frees cap the working set at a few GB.</summary>
    private static double ResidentVramGb(int transformers) => transformers == 1 ? 11.0 : 20.0;

    /// <inheritdoc/>
    public string Name => "ideogram4";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Format = "json", Supports = ["boxes", "text-rendering"], Boxes = "yxyx-1000",
        Guide = "docs/prompting/ideogram-4.md",
    };

    /// <inheritdoc/>
    /// <remarks>Ideogram 4 shares the Flux.2 VAE; its packed-latent mask blend uses the channel-inner variant.
    /// <para><see cref="ImageFeatures.Lora"/> added 2026-08-20. <see cref="Ideogram4Transformer"/> names its blocks
    /// <c>layers.{i}</c>, a root the bare-root LoRA detector only started recognizing in the same change. The merge
    /// covers BOTH DiTs — see the reasoning (and the recorded assumption) at the merge site in
    /// <see cref="Construct"/>.</para></remarks>
    public ImageFeatures Supports => ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.Regional | ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.Refiner | ImageFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ideogram 4.6 edits from references, which is how an init image is read too, so it declares no strength-based img2img and
    /// none of the stages built on it (mask inpaint, refiner).</remarks>
    public ImageFeatures SupportsFor(ResolvedModelVariant? variant) => !IsV46(variant) ? Supports
        : ImageFeatures.RefEdit | ImageFeatures.Regional | ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.Lora;

    /// <inheritdoc/>
    public ImageInputLimits InputLimitsFor(ResolvedModelVariant? variant) => !IsV46(variant) ? ImageInputLimits.DerivedFrom(Supports)
        : new ImageInputLimits(Ideogram46Request.MaxReferences, ReferencesRequireInitImage: false);

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => Ideogram4Variants.Catalog;

    /// <inheritdoc/>
    /// <remarks>4.6 takes natural language too, and an edit has its own caption form; JSON is the form its guide recommends for both.</remarks>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) => !IsV46(variant) ? Prompt
        : new PromptProfile
        {
            Kind = "image", Encoders = ["vlm"], Format = "json", Negative = "none", Supports = ["boxes", "text-rendering"], Boxes = "yxyx-1000",
            MaxTokens = Ideogram4Config.V46.MaxTextTokens,
        };

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: <c>supported_models.py:1965</c> →
    /// <c>ideogram4.Ideogram4Tokenizer</c>, which disables weights (<c>ideogram4.py:42</c>). Positive only —
    /// Ideogram's asymmetric CFG zeroes the text features rather than encoding a negative prompt.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.CondScale;

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "ideogram4", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, Ideogram4Variants.CatalogId, StringComparison.OrdinalIgnoreCase);

    private static bool IsV46(ResolvedModelVariant? variant) => variant?.Is(Ideogram4Variants.V46) == true;

    /// <summary>Ideogram 4's official sampling settings: 20 steps, 1024x1024. The step count picks the nearest official sampler preset, which carries its own per-step asymmetric-CFG schedule, so the guidance value here is inert.</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 20, CfgScale = 7.0f, Width = 1024, Height = 1024 };

    /// <summary>Ideogram 4.6 dev's sampler preset <c>V4_6_TURBO_12</c>: 12 steps without guidance. The reference needs a size for text-to-image; 1024x1024 is its own example. An edit defaults to the size of its first reference.</summary>
    public static ImageDefaults V46Defaults { get; } = new ImageDefaults { Steps = 12, CfgScale = 1.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    public ImageDefaults DefaultsFor(ResolvedModelVariant? variant) => IsV46(variant) ? V46Defaults : FamilyDefaults;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming;

    public IRecipePipeline Construct(RecipeContext context)
    {
        ResolvedModelVariant variant = context.ResolveVariant(Ideogram4Variants.Catalog);
        bool v46 = IsV46(variant);
        double residentGb = ResidentVramGb(v46 ? 1 : 2);
        // Gate BEFORE the multi-minute weight load, not after.
        //
        // This used to be an unconditional ">= 20 GB free or refuse" check, because both 9.3B transformers were held
        // resident for the whole denoise loop. Ideogram4Pipeline now block-streams them (two independent sliding
        // windows), so the resident set is the shared weights plus a couple of blocks — the 20 GB figure only
        // describes the FULLY-RESIDENT layout. Refusing on it made a 12 GB card report an out-of-memory failure that
        // never attempted an allocation (measured: 1 s, 82 MiB peak), which read as a capacity limit in benchmark
        // results when it was a policy.
        //
        // The threshold is therefore now only enforced when streaming is unavailable — vram.lowVram=off, or a
        // backend with no streaming cache. Otherwise the planner decides per generation against real free VRAM.
        // Asked of the backend, not of its class: any GPU backend that reports memory can answer this, and the
        // preflight is about how much VRAM there is rather than about which vendor supplies it.
        (long freeBytes, long totalBytes) = context.Backend.GetVramInfo();
        if (totalBytes > 0)
        {
            double freeGb = freeBytes / (1024.0 * 1024.0 * 1024.0);
            bool canStream = context.Backend.StreamingCache is not null
                && LowVramPolicy.Resolve(context.Backend) != LowVramMode.ForceOff;
            if (freeGb < residentGb && !canStream)
            {
                throw new InvalidOperationException(
                    $"{variant.Variant.DisplayName} needs >= {residentGb:F0} GB free VRAM to hold its {(v46 ? "9.3B transformer" : "two 9.3B transformers")} resident; " +
                    $"this GPU has {freeGb:F1} GB free of {totalBytes / (1024.0 * 1024.0 * 1024.0):F1} GB total, and weight streaming is " +
                    $"disabled ({LowVramPolicy.SettingId}=off). Unset {LowVramPolicy.SettingId} to let the engine " +
                    "stream the transformers, or use a higher-VRAM GPU.");
            }
            if (freeGb < residentGb)
            {
                Logs.Info($"[Ideogram4Recipe] {freeGb:F1} GB free — under the {residentGb:F0} GB fully-resident " +
                    "requirement, so the denoise loop will stream the transformer blocks (slower, but it fits).");
            }
        }
        else
        {
            Logs.Warning($"[Ideogram4Recipe] Non-CUDA backend — {(v46 ? "a 9.3B transformer" : "two 9.3B transformers")} per step will be extremely slow.");
        }
        Logs.Info($"[Ideogram4Recipe] Note: {variant.Variant.DisplayName} weights are under a NON-COMMERCIAL license.");

        // TODO(E-IMG-4): honor user-picked Qwen3-VL / VAE overrides from ImageRequest.Components (the SwarmUI loader
        // read T2IParamTypes.QwenModel/VAE and header-probed the pick, falling back to the canonical component).
        string? uncondPath = v46 ? null
            : ModelDownloader.EnsureSideModelAsync(SideModels.Ideogram4Unconditional, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        // 4.6's ComfyUI release ships the int8 encoder build, the same bytes Qwen-Image 2.1 uses.
        string encoderPath = ModelDownloader.EnsureSideModelAsync(v46 ? SideModels.Qwen3VL_8B_QwenImage21 : SideModels.Qwen3VL_8B, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.Flux2Vae, onProgress: null, context.Cancel).GetAwaiter().GetResult();

        List<IDisposable> loaders = new List<IDisposable>();
        try
        {
            // The Comfy-Org fp8_scaled DiTs are per-tensor fp8 and load as-is. nvfp4ToFp8 covers an nvfp4 build: widening
            // it to F16 would need 35.9 GB for the pair, folding each block scale into fp8 keeps 9.3 GB each.
            Logs.Info($"[Ideogram4Recipe] Loading transformer (9.3B, {variant.Variant.DisplayName}): {Path.GetFileName(context.CheckpointPath)}.");
            Dictionary<string, Tensor> condWeights = LoadTransformer(context.CheckpointPath, loaders);

            Dictionary<string, Tensor>? uncondWeights = null;
            if (uncondPath is not null)
            {
                Logs.Info($"[Ideogram4Recipe] Loading unconditional transformer (9.3B): {Path.GetFileName(uncondPath)}.");
                uncondWeights = LoadTransformer(uncondPath, loaders);
            }

            Logs.Info($"[Ideogram4Recipe] Loading Qwen3-VL-8B text encoder: {Path.GetFileName(encoderPath)}.");
            Dictionary<string, Tensor> encoderWeights = ComponentLoader.Load(encoderPath, "Ideogram4Recipe", CheckpointConvertUtils.RemapQwenLanguageKey, applyFp8Dequant: true, loaders);

            Logs.Info($"[Ideogram4Recipe] Loading Flux.2 VAE: {Path.GetFileName(vaePath)}.");
            Dictionary<string, Tensor> vaeWeights = ComponentLoader.Load(vaePath, "Ideogram4Recipe", keyTransform: null, applyFp8Dequant: false, loaders);

            // Any quant this run's devices have no packed-weight kernel for widens here rather than failing inside
            // the first GEMM. Both DiTs are one model split by role and execute on the same devices, so both go
            // through the same policy; the handles are added to the disposal bag as they are created.
            loaders.Add(QuantizedWeightPolicy.PrepareForBackends(condWeights, context.TransformerBackends));
            if (uncondWeights is not null) loaders.Add(QuantizedWeightPolicy.PrepareForBackends(uncondWeights, context.TransformerBackends));
            if (v46) loaders.Add(QuantizedWeightPolicy.PrepareForBackends(encoderWeights, [context.Backend], DType.BF16));

            Ideogram4Config config = v46 ? Ideogram4Config.V46 : Ideogram4Config.V4;
            Logs.Info($"[Ideogram4Recipe] Building models (dim={config.LlmFeaturesDim} LLM features, {config.MaxTextTokens} max text tokens).");

            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            //
            // BOTH DiTs get the merge, which is the one place Ideogram 4 differs from every other family here.
            // The pair is one model split by role, not a cond/uncond conditioning switch: both are built from the
            // same `Ideogram4Config`, so a LoRA's keys match both identically. Merging only the conditional would
            // leave the negative pass predicting the BASE model's unconditional score, and Ideogram's asymmetric
            // combine (v = gw·pos + (1−gw)·neg, gw≈7) would then amplify the delta ~7× rather than apply it — a
            // silently over-cooked LoRA, which is the same class of failure as the Chroma fused-QKV bug.
            // ASSUMPTION, not verified against upstream: no reference for how `pipeline_ideogram4.py` applies a
            // LoRA to the pair exists (the checkpoint is non-commercial and has no community LoRA ecosystem yet).
            // Confirm against a real LoRA before treating this as settled.
            MergedLoraStack? loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = condWeights },
                "Ideogram4Recipe");
            if (uncondWeights is not null) loraStack?.ApplyTo(uncondWeights, LoraTarget.Transformer, context.Backend);

            Ideogram4Transformer conditional = new Ideogram4Transformer(config);
            conditional.LoadWeights(condWeights);
            Ideogram4Transformer? unconditional = null;
            if (uncondWeights is not null)
            {
                unconditional = new Ideogram4Transformer(config);
                unconditional.LoadWeights(uncondWeights);
            }

            LlamaStyleEncoder textEncoder = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_VL_8B);
            textEncoder.LoadWeights(encoderWeights);

            VaeDecoder vae = new VaeDecoder(VaeConfig.Flux2);
            vae.LoadWeights(vaeWeights);
            VaeEncoder? vaeEncoder = LoaderVaeUtils.TryBuildEncoder(VaeConfig.Flux2, vaeWeights, "Ideogram4Recipe");

            Qwen3Tokenizer tokenizer = new Qwen3Tokenizer(maxLength: config.MaxTextTokens);
            Ideogram4Pipeline pipeline = new Ideogram4Pipeline(context.Backend, textEncoder, conditional, unconditional, vae, vaeEncoder, config);
            Logs.Info($"[Ideogram4Recipe] {variant.Variant.DisplayName} ready.");
            return new Ideogram4RecipePipeline(pipeline, tokenizer, textEncoder, conditional, unconditional, loaders, loraStack)
            {
                CheckpointName = Path.GetFileName(context.CheckpointPath),
                OpenMagicPrompt = v46 ? folder => Ideogram46MagicPrompt.Open(folder, encoderPath, context.Backend) : null,
                // Refused before the transformer is evicted for the caption. The CPU has no packed decode, so it is not refused there.
                CheckMagicPrompt = v46 && context.Backend is not HartsyInference.Core.Backends.Cpu.CpuBackend ? () => Ideogram46MagicPrompt.RefuseInt8Encoder(encoderPath) : null,
            };
        }
        catch (Exception ex)
        {
            Logs.Error("[Ideogram4Recipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>One transformer from a single file or any shard of a set, with the engine's fused attention names. The diffusers layout
    /// (Ideogram 4.6's bf16 release) stores split <c>to_q</c>/<c>to_k</c>/<c>to_v</c> and <c>to_out.0</c>.</summary>
    private static Dictionary<string, Tensor> LoadTransformer(string path, List<IDisposable> loaders)
    {
        CheckpointSource source = CheckpointSource.OpenShards(ShardSetDiscovery.Resolve(path), new CheckpointOpenOptions { Nvfp4ToFp8 = true });
        loaders.Add(source);
        Dictionary<string, Tensor> weights = new(source.Weights.Count, StringComparer.Ordinal);
        int hints = 0;
        foreach ((string key, Tensor tensor) in source.Weights)
        {
            if (key.EndsWith(".scaled_fp8", StringComparison.Ordinal) || key == "scaled_fp8") continue;
            if (ComfyAttentionHint.IsHint(key))
            {
                hints++;
                continue;
            }
            weights[CheckpointConvertUtils.StripTransformerPrefix(key)] = tensor;
        }
        // Ideogram 4.6's int8 file names ComfyUI's int8 attention on most blocks. It is ComfyUI's approximation, not part of the model.
        if (hints > 0)
            Logs.Info($"[Ideogram4Recipe] Dropped {hints} ComfyUI attention hints; the engine runs its own attention.");
        loaders.AddRange(CheckpointConvertUtils.FuseSplitAttention(weights, outputName: "o", queryNormName: "norm_q", keyNormName: "norm_k"));
        return weights;
    }
}
