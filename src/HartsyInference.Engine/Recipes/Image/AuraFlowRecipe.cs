using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>AuraFlow v0.2 / v0.3 recipe (fal/AuraFlow, MMDiT + single-DiT hybrid). The single-file checkpoint bundles the transformer, the Pile-T5-XL text encoder, and the SDXL-family VAE under one safetensors; nothing is resolved as a side model. Lifted from the SwarmUI backend's <c>AuraFlowLoader</c>; constructs the components and drives generation through <see cref="AuraFlowRecipePipeline"/>.</summary>
public sealed class AuraFlowRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "auraflow";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["t5"], Format = "text", Negative = "separate", Supports = [],
        Guide = "docs/prompting/auraflow.md",
    };

    /// <inheritdoc/>
    /// <remarks>AuraFlow reuses the SDXL VAE; the encoder half is built alongside the decoder.
    /// <para><see cref="ImageFeatures.Lora"/> added 2026-08-20. <see cref="HartsyInference.Diffusion.Models.Denoisers.AuraFlowTransformer"/> names its blocks <c>joint_transformer_blocks.{i}</c> / <c>single_transformer_blocks.{i}</c>; the first of those is a root the bare-root LoRA detector only started recognizing in the same change.</para></remarks>
    public ImageFeatures Supports => ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.Refiner | ImageFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: <c>supported_models.py:661</c> →
    /// <c>aura_t5.AuraT5Tokenizer</c> → <c>PT5XlTokenizer</c>, which does NOT disable weights — so they survive
    /// tokenization and ComfyUI interpolates the encoder OUTPUT away from the empty-prompt baseline.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.ComfyBlend;
    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "auraflow", StringComparison.OrdinalIgnoreCase);

    /// <summary>AuraFlow's official sampling settings: 50 steps at guidance 3.5, 1024x1024 (diffusers <c>AuraFlowPipeline.__call__</c>).</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 3.5f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        List<IDisposable> owned = [];
        MergedLoraStack? loraStack = null;
        T5Tokenizer? tokenizer = null;
        AuraFlowPipeline? pipeline = null;
        try
        {
            // One container for either format: an AuraFlow GGUF is a repack of this same bundled file and keeps
            // its key names, so nothing below needs to know which one arrived.
            CheckpointSource source = CheckpointSource.Open(context.CheckpointPath);
            owned.Add(source);
            AuraFlowCheckpointConverter.ConvertedWeights converted = AuraFlowCheckpointConverter.Convert(source.Weights);
            // The native modulation table is reordered, while a diffusers table is borrowed unchanged.
            if (converted.Transformer.TryGetValue("norm_out.linear.weight", out Tensor? reordered)
                && !source.Weights.Values.Contains(reordered, ReferenceEqualityComparer.Instance))
                owned.Add(reordered);
            Logs.Info($"[AuraFlowRecipe] Converted: {converted.Transformer.Count} transformer / {converted.T5.Count} T5 / {converted.Vae.Count} VAE keys.");
            if (converted.Transformer.Count == 0 || converted.T5.Count == 0 || converted.Vae.Count == 0)
            {
                throw new InvalidOperationException("AuraFlow checkpoint is missing one of transformer / T5 / VAE. AuraFlow expects a complete bundled file (the v0.3 fal-released format).");
            }
            // Any quant this run's devices have no packed-weight kernel for widens here rather than failing inside
            // the first GEMM. Tracked immediately so a failure further down frees the widened copies.
            QuantizedWeightPolicy.PreparedWeights prepared =
                QuantizedWeightPolicy.PrepareForBackends(converted.Transformer, context.TransformerBackends);
            owned.Add(prepared);

            AuraFlowConfig config = AuraFlowConfig.V03;
            Logs.Info($"[AuraFlowRecipe] Building transformer ({config.NumDoubleBlocks} double + {config.NumSingleBlocks} single, V03 preset).");
            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = converted.Transformer },
                "AuraFlowRecipe");
            DType vaeDtype = VaePrecisionHelper.PreferredVaeDtype(context.Backend);
            (AuraFlowTransformer transformer, T5TextEncoder t5, Dictionary<string, Tensor> vaeWeights) =
                LoadComponents(config, converted, vaeDtype, owned);
            VaeDecoder vae = new VaeDecoder(VaeConfig.AuraFlow);
            vae.LoadWeights(vaeWeights);
            VaeEncoder? vaeEncoder = LoaderVaeUtils.TryBuildEncoder(VaeConfig.AuraFlow, vaeWeights, "AuraFlowRecipe");

            // Pile-T5-XL needs its OWN SentencePiece (same 32128 vocab size as Google T5 v1.1 but different
            // token-ID assignments) — the embedded Google-T5 spiece denoises into a coherent image but not the
            // prompted one, since every token id maps to the wrong piece.
            string spiecePath = ModelDownloader.EnsureSideModelAsync(SideModels.PileT5XlSpiece, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            // Pile-T5 puts </s> at 2 and pads with <s> at 1 (fal/AuraFlow-v0.3 tokenizer_config.json; ComfyUI
            // aura_t5.py `special_tokens={"end": 2, "pad": 1}`), not T5's 1 and 0.
            tokenizer = new T5Tokenizer(spiecePath, maxLength: 256, endId: 2, paddingId: 1);

            pipeline = new AuraFlowPipeline(context.Backend, t5, transformer, vae, vaeEncoder, config);
            Logs.Info("[AuraFlowRecipe] AuraFlow ready.");
            return new AuraFlowRecipePipeline(pipeline, tokenizer, new CompositeDisposable([.. Enumerable.Reverse(owned)]), loraStack);
        }
        catch (Exception ex)
        {
            Logs.Error("[AuraFlowRecipe] Construction failed.", ex);
            new CompositeDisposable([pipeline, tokenizer, .. Enumerable.Reverse(owned), loraStack]).Dispose();
            throw;
        }
    }

    /// <summary>Registers components and private copies with the recipe before a later load can fail.</summary>
    internal static (AuraFlowTransformer Transformer, T5TextEncoder Encoder, Dictionary<string, Tensor> Vae) LoadComponents(
        AuraFlowConfig config, AuraFlowCheckpointConverter.ConvertedWeights converted, DType vaeDtype, List<IDisposable> owned)
    {
        owned.EnsureCapacity(checked(owned.Count + converted.Vae.Count + 4));
        AuraFlowTransformer transformer = new(config);
        owned.Add(transformer);
        // The transformer borrows F32 embeddings and otherwise widens them without returning an owner.
        Dictionary<string, Tensor> weights = converted.Transformer;
        weights["pos_embed.pos_embed"] = TensorCasts.EnsureF32(weights["pos_embed.pos_embed"], owned);
        weights["register_tokens"] = TensorCasts.EnsureF32(weights["register_tokens"], owned);
        transformer.LoadWeights(weights);

        T5TextEncoder encoder = new(T5TextEncoderConfig.PileT5Xl);
        owned.Add(encoder);
        encoder.LoadWeights(converted.T5);

        Dictionary<string, Tensor> vae = VaePrecisionHelper.CastVaeWeights(converted.Vae, vaeDtype);
        foreach ((string key, Tensor tensor) in vae)
            if (!ReferenceEquals(tensor, converted.Vae[key])) owned.Add(tensor);
        return (transformer, encoder, vae);
    }
}
