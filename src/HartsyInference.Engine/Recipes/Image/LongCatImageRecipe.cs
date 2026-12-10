using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>LongCat-Image recipe (Meituan, 6B, Apache-2.0): the Flux block structure (<see cref="FluxTransformer"/> built from
/// <see cref="FluxConfig.LongCatImage"/>), the Qwen2.5-VL-7B encoder (<see cref="SideModels.Qwen25Vl7BHunyuan"/>, the same fp8 file Qwen-Image
/// reads) and the Flux.1 VAE (<see cref="SideModels.FluxAe"/>). The transformer is the only file the checkpoint holds; the encoder and VAE
/// resolve as side models. Drives through <see cref="LongCatImageRecipePipeline"/>.</summary>
public sealed class LongCatImageRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "longcat-image";

    /// <inheritdoc/>
    /// <remarks>Also matches the edit builds' catalog ids, which resolve to this family as Flux.1 Fill's do to <c>flux1</c>.</remarks>
    public bool Matches(string familyId) =>
        string.Equals(familyId, "longcat-image", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, LongCatImageVariants.EditCatalogId, StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, LongCatImageVariants.EditTurboCatalogId, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    /// <remarks>Quoted text is tokenized per character, which is what the card means by character-level text rendering; the guide
    /// lands with the docs PR.</remarks>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["vlm"], Format = "text", Negative = "separate",
    };

    /// <inheritdoc/>
    /// <remarks>Edit-Turbo samples without CFG, so it takes no negative prompt.</remarks>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        LongCatImageVariants.IsTurbo(variant) ? Prompt! with { Negative = "none" } : Prompt;

    /// <inheritdoc/>
    /// <remarks>The family-level union; the edit builds add reference editing (<see cref="SupportsFor"/>). Img2img and inpaint are not wired.</remarks>
    public ImageFeatures Supports => ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.RefEdit;

    /// <inheritdoc/>
    /// <remarks>Reference conditioning on the text-to-image build would feed it an edit template it never saw, so only the edit builds declare it.</remarks>
    public ImageFeatures SupportsFor(ResolvedModelVariant? variant) =>
        variant is not null && !LongCatImageVariants.IsEdit(variant) ? Supports & ~ImageFeatures.RefEdit : Supports;

    /// <inheritdoc/>
    public ImageInputLimits InputLimits => ImageInputLimits.SingleInitImage;

    /// <inheritdoc/>
    public ImageInputLimits InputLimitsFor(ResolvedModelVariant? variant) =>
        variant is not null && !LongCatImageVariants.IsEdit(variant) ? ImageInputLimits.DerivedFrom(SupportsFor(variant)) : InputLimits;

    /// <summary>SwarmUI's documented values for LongCat-Image (<c>Obscure Model Support.md</c>): CFG 4 (the official recommendation) and
    /// "normal" step counts such as 20, at 1024x1024. Upstream's own sampling defaults are 50 steps at guidance 4.5 (diffusers
    /// <c>LongCatImagePipeline.__call__</c>; the model card's snippet uses 4.0), which an explicit request can still ask for.</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 20, CfgScale = 4.0f, Width = 1024, Height = 1024 };

    /// <summary>LongCat-Image-Edit: SwarmUI has no edit class, so upstream's: 50 steps at guidance 4.5 (diffusers <c>LongCatImageEditPipeline.__call__</c>).
    /// The size follows the reference image, so Width and Height are only the nominal 1 MP.</summary>
    public static ImageDefaults EditDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 4.5f, Width = 1024, Height = 1024 };

    /// <summary>LongCat-Image-Edit-Turbo: 8 steps with no CFG (the model card: "8 NFEs", guidance 1).</summary>
    public static ImageDefaults EditTurboDefaults { get; } = new ImageDefaults { Steps = 8, CfgScale = 1.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    public ImageDefaults DefaultsFor(ResolvedModelVariant? variant) =>
        LongCatImageVariants.IsTurbo(variant) ? EditTurboDefaults : LongCatImageVariants.IsEdit(variant) ? EditDefaults : FamilyDefaults;

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => LongCatImageVariants.Catalog;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.ComponentPlacement;


    /// <summary>The builds share one structure, so a file name or the default is only a guess: a renamed edit file would run as text-to-image
    /// and the reverse. One line says what was chosen and how to name the build instead.</summary>
    private static void WarnWhenTheVariantIsAGuess(RecipeContext context, ResolvedModelVariant variant)
    {
        if (GuessWarning(Path.GetFileName(context.CheckpointPath), variant) is { } warning)
        {
            Logs.Warning(warning);
        }
    }

    /// <summary>The warning for a variant that is only a guess, or null when the weights, metadata or the caller decided it.</summary>
    internal static string? GuessWarning(string fileName, ResolvedModelVariant variant)
    {
        if (variant.Source is not (ModelVariantSource.Filename or ModelVariantSource.Default))
        {
            return null;
        }
        return $"[LongCatImageRecipe] '{fileName}' is read as {variant.Variant.DisplayName} "
            + $"({(variant.Source == ModelVariantSource.Filename ? "from its file name" : "no variant signal found")}); the text-to-image, Dev and edit builds "
            + "share their structure, so a renamed file is read as that name. Name the build to override: -m longcat-image:base, :dev, :edit or :edit-turbo "
            + "(or the catalog ids longcat-image-edit and longcat-image-edit-turbo).";
    }

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        ResolvedModelVariant variant = context.ResolveVariant(LongCatImageVariants.Catalog);
        bool edit = LongCatImageVariants.IsEdit(variant);
        WarnWhenTheVariantIsAGuess(context, variant);
        List<IDisposable> loaders = [];
        try
        {
            // A Comfy repack keeps BFL names with fused qkv; Meituan's own file is diffusers-named. One converter reads both.
            CheckpointSource source = CheckpointSource.Open(context.CheckpointPath, CheckpointOpenOptions.ForResidentNvfp4(context.TransformerBackends));
            loaders.Add(source);
            Dictionary<string, Tensor> transformerWeights =
                FluxCheckpointConverter.Convert(source.Weights, FluxConfig.LongCatImage.TimeEmbedKeyPrefix).Transformer;
            if (transformerWeights.Count == 0)
            {
                throw new InvalidOperationException("LongCat-Image: this checkpoint contains no transformer weights.");
            }
            FluxConfig config = FluxConfig.LongCatImage;
            (int doubleBlocks, int singleBlocks, bool hasGuidance) = FluxCheckpointConverter.DetectArchitecture(transformerWeights);
            if (doubleBlocks != config.Depth || singleBlocks != config.DepthSingleBlocks || hasGuidance)
            {
                throw new InvalidOperationException(
                    $"LongCat-Image expects {config.Depth} double and {config.DepthSingleBlocks} single blocks without a guidance embedder; "
                    + $"'{Path.GetFileName(context.CheckpointPath)}' has {doubleBlocks} and {singleBlocks} (guidance: {hasGuidance}).");
            }
            if (transformerWeights["context_embedder.weight"].Shape[1] != config.ContextInDim)
            {
                throw new InvalidOperationException(
                    $"LongCat-Image expects {config.ContextInDim}-wide text features; this checkpoint's context embedder takes "
                    + $"{transformerWeights["context_embedder.weight"].Shape[1]}.");
            }

            QuantizedWeightPolicy.PreparedWeights prepared =
                QuantizedWeightPolicy.PrepareForBackends(transformerWeights, context.TransformerBackends);
            loaders[0] = new CompositeDisposable(source, prepared);
            FluxTransformer transformer = new(config);
            loaders.Add(transformer);
            transformer.LoadWeights(transformerWeights);

            string encoderPath = ModelDownloader.EnsureSideModelAsync(SideModels.Qwen25Vl7BHunyuan, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            SafeTensorsLoader encoderLoader = new();
            encoderLoader.Load(encoderPath);
            loaders.Add(encoderLoader);
            IReadOnlyDictionary<string, Tensor> encoderWeights = encoderLoader.GetAllTensors();
            LlamaStyleEncoder textEncoder = new(LlamaStyleEncoderConfig.Qwen2_5_VL_7B);
            loaders.Add(textEncoder);
            textEncoder.LoadWeights(encoderWeights);
            Logs.Info("[LongCatImageRecipe] Qwen2.5-VL-7B resolved as side model.");
            // An edit reads its reference through the encoder's own vision tower (the same weights file Qwen-Image-Edit reads).
            Qwen25VlMultimodalEncoder? multimodal = null;
            if (edit)
            {
                if (!encoderWeights.ContainsKey("visual.patch_embed.proj.weight"))
                {
                    throw new InvalidOperationException("LongCat-Image editing needs the Qwen2.5-VL vision tower, which this text encoder file does not carry.");
                }
                Qwen25VlVisionConfig visionConfig = Qwen25VlVisionConfig.Qwen2_5_VL_7B;
                Qwen25VlVisionEncoder vision = new(visionConfig);
                loaders.Add(vision);
                vision.LoadWeights(encoderWeights);
                multimodal = new Qwen25VlMultimodalEncoder(textEncoder, vision, new Qwen25VlImageProcessor(visionConfig));
                Logs.Info("[LongCatImageRecipe] Qwen2.5-VL vision tower loaded: reference editing available.");
            }
            // The fp8 encoder casts per GEMM; caching those casts would double its footprint on a 12 GB card.
            if (encoderWeights.Values.Any(t => t.DType.IsFp8))
            {
                RecipeBackendFlags.DisableCacheWeightCasts(context, "LongCatImageRecipe", onlyWithoutNativeFp8Gemm: true);
            }

            string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.FluxAe, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            (Dictionary<string, Tensor> vaeWeights, SafeTensorsLoader vaeLoader) = LoaderVaeUtils.LoadFluxVaeF32(vaePath);
            loaders.Add(vaeLoader);
            vaeWeights = VaePrecisionHelper.CastVaeWeights(vaeWeights, VaePrecisionHelper.PreferredVaeDtype(context.Backend));
            VaeDecoder vae = new(VaeConfig.Flux);
            vae.LoadWeights(vaeWeights);
            VaeEncoder? vaeEncoder = edit ? LoaderVaeUtils.BuildEncoder(VaeConfig.Flux, vaeWeights, "LongCatImageRecipe") : null;

            LongCatImagePipeline pipeline = new(context.Backend, textEncoder, transformer, vae)
            {
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
                MultimodalEncoder = multimodal,
                VaeEncoder = vaeEncoder,
                // Edit-Turbo's scheduler config fixes mu at 1.15; the edit builds run plain CFG, only text-to-image renormalizes.
                BaseShift = LongCatImageVariants.IsTurbo(variant) ? 1.15 : 0.5,
                CfgRenorm = !edit,
            };
            loaders.Add(pipeline);
            Qwen3Tokenizer tokenizer = new(maxLength: LongCatImagePrompt.MaxTokens);
            loaders.Add(tokenizer);
            Logs.Info($"[LongCatImageRecipe] {variant.Variant.DisplayName} ready (Qwen2.5-VL-7B encoder; flow-match Euler, dynamic shift).");
            return new LongCatImageRecipePipeline(pipeline, tokenizer, multimodal, variant, loaders);
        }
        catch (Exception ex)
        {
            Logs.Error("[LongCatImageRecipe] Construction failed.", ex);
            for (int i = loaders.Count - 1; i >= 0; i--)
            {
                loaders[i].Dispose();
            }
            throw;
        }
    }
}
