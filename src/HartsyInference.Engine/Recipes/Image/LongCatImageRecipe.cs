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
    public bool Matches(string familyId) => string.Equals(familyId, "longcat-image", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    /// <remarks>Quoted text is tokenized per character, which is what the card means by character-level text rendering; the guide
    /// lands with the docs PR.</remarks>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["vlm"], Format = "text", Negative = "separate",
    };

    /// <inheritdoc/>
    public ImageFeatures Supports => ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed;

    /// <summary>SwarmUI's documented values for LongCat-Image (<c>Obscure Model Support.md</c>): CFG 4 (the official recommendation) and
    /// "normal" step counts such as 20, at 1024x1024. Upstream's own sampling defaults are 50 steps at guidance 4.5 (diffusers
    /// <c>LongCatImagePipeline.__call__</c>; the model card's snippet uses 4.0), which an explicit request can still ask for.</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 20, CfgScale = 4.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => LongCatImageVariants.Catalog;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.ComponentPlacement;

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        ResolvedModelVariant variant = context.ResolveVariant(LongCatImageVariants.Catalog);
        if (LongCatImageVariants.IsEdit(variant))
        {
            throw new NotSupportedException(
                $"'{Path.GetFileName(context.CheckpointPath)}' is a {variant.Variant.DisplayName} checkpoint. Reference editing is not wired "
                + "into this engine yet, and running it as text-to-image would ignore the image. Use the text-to-image LongCat-Image file.");
        }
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

            LongCatImagePipeline pipeline = new(context.Backend, textEncoder, transformer, vae)
            {
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
            };
            loaders.Add(pipeline);
            Qwen3Tokenizer tokenizer = new(maxLength: LongCatImagePrompt.MaxTokens);
            loaders.Add(tokenizer);
            Logs.Info("[LongCatImageRecipe] LongCat-Image ready (Qwen2.5-VL-7B encoder; flow-match Euler, dynamic shift).");
            return new LongCatImageRecipePipeline(pipeline, tokenizer, loaders);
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
