using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Placement;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Ovis-Image recipe (AIDC-AI, 7B, Apache-2.0; arXiv 2511.22982): a Flux.1-shaped DiT with gated MLPs, 6 double and 27 single blocks, conditioned on the Qwen3-1.7B language tower of Ovis2.5 and decoded by the Flux.1 VAE. The checkpoint is Comfy-Org's BFL-layout repack (<c>ovis_image_bf16.safetensors</c>), loaded through <see cref="FluxCheckpointConverter"/> and run by the shared <see cref="FluxTransformer"/> built from <see cref="FluxConfig.OvisImage"/>; the text encoder (<see cref="SideModels.OvisTextEncoder"/>) and VAE (<see cref="SideModels.FluxAe"/>) resolve as side models. Drives through <see cref="OvisImageRecipePipeline"/>.</summary>
/// <remarks>Text-to-image with a separate negative prompt, true CFG. LoRA, ControlNet, img2img and regional prompting are not wired, so they are not declared.</remarks>
public sealed class OvisImageRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "ovis-image";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        // No Guide: no reviewed prompting guide covers Ovis-Image yet (the model card says only English and Chinese, quoted text).
        Kind = "image", Encoders = ["llm"], Format = "text", Negative = "separate", Supports = ["text-rendering"],
    };

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "ovis-image", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    /// <remarks>Seamless tiling and the variation seed live in the shared pipeline base (conv padding and the starting noise).</remarks>
    public ImageFeatures Supports => ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed;

    /// <summary>Ovis-Image's official sampling settings: 50 steps at CFG 5.0, 1024x1024 (the model card's diffusers and PyTorch examples; SwarmUI <c>Obscure Model Support.md</c>, Ovis: official CFG 5, 50 steps recommended).</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 5.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    /// <remarks>The 14.7 GB BF16 DiT streams block by block on a 12 GB card; the text encoder and VAE can sit on their own devices. DiT sharding and CFG parallelism are not wired.</remarks>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.ComponentPlacement;

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.FluxAe, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        string encoderPath = ModelDownloader.EnsureSideModelAsync(SideModels.OvisTextEncoder, onProgress: null, context.Cancel).GetAwaiter().GetResult();

        List<IDisposable> loaders = new();
        IDisposable? checkpoint = null;
        try
        {
            CheckpointSource source = CheckpointSource.Open(context.CheckpointPath);
            checkpoint = source;
            FluxCheckpointConverter.ConvertedWeights converted = FluxCheckpointConverter.Convert(source.Weights);
            if (!converted.Transformer.ContainsKey("context_embedder_norm.weight"))
            {
                throw new InvalidOperationException(
                    $"'{Path.GetFileName(context.CheckpointPath)}' is not an Ovis-Image transformer: it has no txt_norm / gated-MLP keys (a Flux.1 checkpoint runs through the flux1 family).");
            }
            (int doubleBlocks, int singleBlocks, bool hasGuidance) = FluxCheckpointConverter.DetectArchitecture(converted.Transformer);
            FluxConfig config = FluxConfig.OvisImage;
            if (doubleBlocks != config.Depth || singleBlocks != config.DepthSingleBlocks || hasGuidance)
            {
                throw new InvalidOperationException(
                    $"Ovis-Image expects {config.Depth} double and {config.DepthSingleBlocks} single blocks without a guidance embedder; this checkpoint has {doubleBlocks}/{singleBlocks} (guidance={hasGuidance}).");
            }
            QuantizedWeightPolicy.PreparedWeights prepared =
                QuantizedWeightPolicy.PrepareForBackends(converted.Transformer, context.TransformerBackends);
            checkpoint = new CompositeDisposable(source, prepared);
            Logs.Info($"[OvisImageRecipe] Building transformer ({config.HiddenSize} hidden, {doubleBlocks} double / {singleBlocks} single).");
            FluxTransformer transformer = new(config);
            transformer.LoadWeights(converted.Transformer);

            // The file also ships the unused vision tower and visual tokenizer; only the language tower is read.
            (Dictionary<string, Tensor> encoderWeights, CheckpointSource encoderSource) = ComponentLoader.Load(
                encoderPath, "OvisImageRecipe", key => key.StartsWith("model.", StringComparison.Ordinal) ? key : null, applyFp8Dequant: true);
            loaders.Add(encoderSource);
            LlamaStyleEncoder encoder = new(LlamaStyleEncoderConfig.Qwen3_1_7B);
            encoder.LoadWeights(encoderWeights);

            (Dictionary<string, Tensor> vaeWeights, ModelAssets.SafeTensors.SafeTensorsLoader vaeLoader) = LoaderVaeUtils.LoadFluxVaeF32(vaePath);
            loaders.Add(vaeLoader);
            if (vaeWeights.Count == 0)
                throw new InvalidOperationException($"VAE file '{vaePath}' has no usable VAE tensors.");
            vaeWeights = VaePrecisionHelper.CastVaeWeights(vaeWeights, VaePrecisionHelper.PreferredVaeDtype(context.Backend));
            VaeDecoder vae = new(VaeConfig.Flux);
            vae.LoadWeights(vaeWeights);

            OvisImagePipeline pipeline = new(context.Backend, transformer, vae, config)
            {
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
            };
            Logs.Info("[OvisImageRecipe] Ovis-Image ready.");
            return new OvisImageRecipePipeline(pipeline, encoder, OvisImageTextConditioning.CreateTokenizer(), context.TextEncoderBackendOrDefault,
                checkpoint, loaders);
        }
        catch (Exception ex)
        {
            Logs.Error("[OvisImageRecipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders) loader.Dispose();
            checkpoint?.Dispose();
            throw;
        }
    }
}
