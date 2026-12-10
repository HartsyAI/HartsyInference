using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>FLUX.3 Klein recipe (Black Forest Labs, ~5.6B per-mode + joint DiT; text-to-image, editing with up to 10
/// references, native layout boxes). The checkpoint is the transformer in BFL's and ComfyUI's single-file layout (BF16, int8
/// ConvRot, NVFP4 or fp8r) or any one shard of the diffusers <c>transformer/</c> folder; the Qwen3-VL-4B text encoder (<see cref="SideModels.Qwen3VL_4B"/>, the file SwarmUI loads for this
/// class; BFL's int8 ConvRot copy works as a component override) and the Flux.2 VAE
/// (<see cref="SideModels.Flux2Vae"/>) resolve as side models. Full vs step-distilled is structural (see
/// <see cref="Flux3Variants"/>). Drives through <see cref="Flux3RecipePipeline"/>.</summary>
public sealed class Flux3Recipe : IArchitectureRecipe
{
    /// <summary>Refuses the CFG-parallel, DiT-shard and context-parallel placements before the memory report (see IArchitectureRecipe).</summary>
    public bool RefusesUnhonouredPlacements => true;

    /// <summary>The full build's sampling settings (ComfyUI template): 25 steps at true-CFG 3.5, 1024². The <c>er_sde</c> sampler
    /// is SwarmUI core's for Flux 3 Image (<c>WorkflowGenerator.cs</c>; <c>Model Support.md</c>, Flux 3 Image). The distilled
    /// build keeps the pipeline's sampler: its flow-map step targets the sampler's own sigmas.</summary>
    public static ImageDefaults BaseDefaults { get; } = new ImageDefaults { Revision = 2, Steps = 25, CfgScale = 3.5f, Sampler = "er_sde", Width = 1024, Height = 1024 };

    /// <summary>The step-distilled build's settings: 16 steps (4–16) at CFG 1 (SwarmUI <c>Model Support.md</c>, Flux 3 Image 'sd').</summary>
    public static ImageDefaults DistilledDefaults { get; } = new ImageDefaults { Revision = 2, Steps = 16, CfgScale = 1.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public string Name => "flux3";

    /// <inheritdoc/>
    /// <remarks>The guide documents the <c>yxyx-1000</c> layout form for FLUX 3 Image, the API flagship, and applies it to Klein only
    /// as an inference, so neither Klein build claims boxes. It gives no negative guidance for Base, so only the distilled build says none.</remarks>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["vlm"], Format = "text", Supports = ["text-rendering"], Guide = "docs/prompting/flux-3.md",
    };

    /// <inheritdoc/>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        variant is not null && variant.Is(Flux3Variants.Distilled) ? Prompt! with { Negative = "none" } : Prompt;

    /// <inheritdoc/>
    /// <remarks>Regional prompts become the model's own layout table (<see cref="LayoutPromptBuilder"/>) rather than an
    /// attention bias; references and the init image are both VAE-encoded, so edits need no vision tower.</remarks>
    public ImageFeatures Supports => ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.RefEdit | ImageFeatures.Regional
        | ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ten references, plus an init image that is denoised; an init image in Reference mode is one of the ten.
    /// References stand alone.</remarks>
    public ImageInputLimits InputLimits => new ImageInputLimits(Flux3Config.ReferenceImageLimit + 1, ReferencesRequireInitImage: false,
        MaxReferences: Flux3Config.ReferenceImageLimit);

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: ComfyUI's <c>Qwen3VLTokenizer</c> passes
    /// <c>disable_weights=True</c>, so the prompt is encoded at weight 1 and each token's cond row is scaled afterwards.
    /// Nothing is trimmed off the encoder output, so the alignment offset is 0.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.CondScale;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming;

    /// <inheritdoc/>
    public ImageDefaults Defaults => DistilledDefaults;

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => Flux3Variants.Catalog;

    /// <inheritdoc/>
    public ImageDefaults DefaultsFor(ResolvedModelVariant? variant) =>
        variant is not null && variant.Is(Flux3Variants.Base) ? BaseDefaults : DistilledDefaults;

    /// <inheritdoc/>
    public string? PromptUpsamplerRepo => "black-forest-labs/flux-3-image-klein-pup";

    /// <inheritdoc/>
    public IPromptUpsampler OpenPromptUpsampler(string folder, IBackend backend, string? precision) => Flux3PromptUpsampler.Load(folder, backend, precision);

    /// <inheritdoc/>
    public IReadOnlyList<ImageData> ReferencesOf(ImageRequest request) => Flux3References.Collect(request);

    /// <inheritdoc/>
    public (int Width, int Height)? OutputSizeFrom(ImageRequest request) => Flux3References.OutputSize(request);

    /// <inheritdoc/>
    public bool Matches(string familyId) =>
        string.Equals(familyId, "flux3", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "flux3-klein", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "flux3-klein-base", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        UnhonouredBackends.Refuse(context, "FLUX.3", warn: false);
        string fileName = Path.GetFileName(context.CheckpointPath);
        ResolvedModelVariant variant = context.ResolveVariant(Flux3Variants.Catalog);
        List<IDisposable> owned = new List<IDisposable>();
        try
        {
            CheckpointSource source = CheckpointSource.OpenShards(ShardSetDiscovery.Resolve(context.CheckpointPath),
                CheckpointOpenOptions.ForNvfp4Consumer(context.Backend) with { WidenRowScaledFp8 = true });
            owned.Add(source);
            CheckpointAttentionHints.Warn(source.Weights, "Flux3Recipe");
            Dictionary<string, Tensor> converted = Flux3CheckpointConverter.ConvertTransformer(source.Weights);
            // context.TransformerBackends is the primary alone: UnhonouredBackends.Refuse above rejected every other transformer placement.
            owned.Add(QuantizedWeightPolicy.PrepareForBackends(converted, context.TransformerBackends));
            Flux3Config config = Flux3Config.FromWeights(converted);
            Logs.Info($"[Flux3Recipe] {variant.Variant.DisplayName} ({variant.Source}): {fileName}, hidden={config.HiddenSize}, "
                + $"{config.Depth} per-mode + {config.DepthSingleBlocks} joint blocks, flow map={config.FlowMap}.");

            Flux3Transformer transformer = new Flux3Transformer(config);
            owned.Add(transformer);
            // Merged before LoadWeights: device caches are identity-keyed, so a later merge would never be seen.
            MergedLoraStack? loraStack = RecipeLoraMerge.Apply(context, new LoraMergeTargets { Transformer = converted }, "Flux3Recipe");
            if (loraStack is not null) owned.Add(loraStack);
            transformer.LoadWeights(converted);

            string encoderPath = ModelFileLocator.RequireOrEnsure(context.Components?.Qwen, SideModels.Qwen3VL_4B,
                "Qwen3-VL-4B text encoder", context.Cancel, "text_encoders", "clip");
            (Dictionary<string, Tensor> encoderWeights, CheckpointSource encoderSource) = ComponentLoader.Load(
                encoderPath, "Flux3Recipe", CheckpointConvertUtils.RemapQwenLanguageKey, applyFp8Dequant: true);
            owned.Add(encoderSource);
            LlamaStyleEncoder encoder = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_VL_4B);
            owned.Add(encoder);
            encoder.LoadWeights(encoderWeights);

            string vaePath = ModelFileLocator.RequireOrEnsure(context.Components?.Vae, SideModels.Flux2Vae, "Flux.2 VAE",
                context.Cancel, "VAE", "vae");
            Flux2VaeComponents vae = Flux2VaeComponents.Load(vaePath, "Flux3Recipe");
            owned.Add(vae);

            Flux3Pipeline pipeline = new Flux3Pipeline(context.Backend, encoder, transformer, vae.Decoder, vae.Encoder, vae.BnMean, vae.BnVar);
            owned.Add(pipeline);
            Qwen3Tokenizer tokenizer = new Qwen3Tokenizer();
            owned.Add(tokenizer);
            Logs.Info("[Flux3Recipe] FLUX.3 Klein ready.");
            return new Flux3RecipePipeline(pipeline, tokenizer, config, variant, owned);
        }
        catch (Exception ex)
        {
            Logs.Error("[Flux3Recipe] Construction failed.", ex);
            new CompositeDisposable([.. Enumerable.Reverse(owned)]).Dispose();
            throw;
        }
    }
}
