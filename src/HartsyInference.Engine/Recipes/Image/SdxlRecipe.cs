using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.SafeTensors;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Reference recipe: SDXL (dual-CLIP). The architecture every other family is measured against, and the worked example the lifted per-family recipes follow. Loads and converts the LDM checkpoint itself (rather than through <see cref="PipelineFactory.LoadSdxl"/>) so it can merge the request's LoRA stack into the UNet/CLIP weights, build the VAE <em>encoder</em> that img2img and inpaint need, and hand the text encoders to <see cref="SdxlRecipePipeline"/> for weighted-prompt conditioning.</summary>
public sealed class SdxlRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "sdxl";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["clip"], Format = "tags", Negative = "separate",
        Supports = ["weights", "break", "regions"], Guide = "docs/prompting/sdxl.md",
    };

    /// <inheritdoc/>
    public ImageFeatures Supports =>
        ImageFeatures.Lora | ImageFeatures.ControlNet | ImageFeatures.IpAdapter | ImageFeatures.Refiner
        | ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.VariationSeed | ImageFeatures.SeamlessTiling
        | ImageFeatures.PromptScheduling;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>; applied by
    /// <c>WeightedConditioning</c>, which blends each token's CLIP output against the empty-prompt baseline.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.ComfyBlend;

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "sdxl", StringComparison.OrdinalIgnoreCase);

    /// <summary>SDXL's official sampling settings: 50 steps at CFG 5.0, 1024x1024 (diffusers <c>StableDiffusionXLPipeline.__call__</c>).</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 5.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.CfgParallel | MemoryCapabilities.ComponentPlacement
        | MemoryCapabilities.ResidentCfgReplica;

    /// <inheritdoc/>
    public RecipeMemoryModel DescribeMemory(CheckpointHeader header) => new()
    {
        // Construct holds every component in owned F32 storage, including already-F32 mapped tensors.
        StagedWeightType = DType.F32,
        // Construct resolves a separate VAE only when SdxlCheckpointConverter converts no VAE tensors.
        // A generic vae.* prefix or unrelated first_stage_model.* metadata does not satisfy that loader.
        Vae = header.Descriptors.Keys.Any(static key => key.StartsWith("first_stage_model.", StringComparison.Ordinal)
            && CheckpointConvertUtils.ConvertVaeKey(key["first_stage_model.".Length..]) is not null)
            ? null : SideModels.SdxlVae,
        RetainDenoiser = SdxlPipeline.RequiresUnetRetention,
        DenoiserActivationBytes = CheckpointMemoryProfile.DefaultDenoiserWorkspace,
        VaeActivationBytes = request => VaeDecoder.EstimateTiledDecodeBytes(VaeConfig.Sdxl,
            Math.Max(1, request.Height / 8), Math.Max(1, request.Width / 8), DType.F32.SizeInBytes, 1),
    };

    private static string ResolveComponent(ModelAsset asset, string component, CancellationToken cancel)
    {
        string target = ModelDownloader.TargetPath(asset);
        try
        {
            return ModelDownloader.EnsureSideModelAsync(asset, onProgress: null, cancel).GetAwaiter().GetResult();
        }
        catch (Exception ex)
        {
            Logs.Error($"[SdxlRecipe] {component} could not be resolved as a separate file.", ex);
            throw new InvalidOperationException(
                $"SDXL: this checkpoint does not bundle {component}, and it could not be resolved as a separate file. "
                + $"Looked for '{target}'; the download from HuggingFace '{asset.Repo}/{asset.RepoPath}' failed: {ex.Message}", ex);
        }
    }

    /// <summary>Detach mapped VAE tensors in place and retain the F32 conversions owned by the caller.</summary>
    internal static Dictionary<string, Tensor> TakeSideVaeWeights(Dictionary<string, Tensor> weights, string path)
    {
        ArgumentNullException.ThrowIfNull(weights);
        if (weights.Count == 0)
            throw new InvalidOperationException($"SDXL: the VAE file '{path}' contains no usable VAE tensors.");
        try
        {
            foreach (string key in weights.Keys.ToArray())
            {
                Tensor source = weights[key];
                // LoadFluxVaeF32 already widened F16 and BF16. CastTo(F32) would duplicate that owned storage.
                if (source.OwnsMemory && source.DType == DType.F32) continue;
                weights[key] = source.CastTo(DType.F32);
                if (source.OwnsMemory) source.Dispose();
            }
            return weights;
        }
        catch
        {
            // Includes both newly detached copies and conversions made before this pass.
            foreach (Tensor weight in weights.Values)
                if (weight.OwnsMemory) weight.Dispose();
            throw;
        }
    }

    public IRecipePipeline Construct(RecipeContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        // One container for either format, and it folds fp8/int8 companions before the converter sees them —
        // an SDXL fp8_scaled or GGUF UNet was previously invisible to this recipe.
        using HartsyInference.ModelAssets.Checkpoints.CheckpointSource loader =
            HartsyInference.ModelAssets.Checkpoints.CheckpointSource.Open(context.CheckpointPath);
        SdxlCheckpointConverter.ConvertedWeights converted = SdxlCheckpointConverter.Convert(
            new Dictionary<string, HartsyInference.Core.Tensors.Tensor>(loader.Weights, StringComparer.Ordinal));
        MergedLoraStack? loraStack = null;
        try
        {
            Dictionary<string, Tensor> unetWeights = WeightStaging.ToOwnedF32(converted.UNet);
            Dictionary<string, Tensor> clipLWeights = WeightStaging.ToOwnedF32(converted.ClipL);
            Dictionary<string, Tensor> clipGWeights = WeightStaging.ToOwnedF32(converted.ClipG);
            Dictionary<string, Tensor> vaeWeights = WeightStaging.ToOwnedF32(converted.Vae);
            if (vaeWeights.Count == 0)
            {
                // A checkpoint that omits its VAE takes the canonical SDXL VAE from its own file, as the SD3 recipe does.
                string path = ResolveComponent(SideModels.SdxlVae, "VAE", context.Cancel);
                (Dictionary<string, Tensor> staged, SafeTensorsLoader vaeLoader) = LoaderVaeUtils.LoadFluxVaeF32(path);
                using (vaeLoader)
                {
                    vaeWeights = TakeSideVaeWeights(staged, path);
                }
                Logs.Info($"[SdxlRecipe] VAE resolved as a separate file: {path}.");
            }

            loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Unet = unetWeights, ClipL = clipLWeights, ClipG = clipGWeights },
                "SdxlRecipe");

            ClipTextEncoder clipL = new ClipTextEncoder(ClipTextEncoderConfig.SdxlClipL);
            clipL.LoadWeights(clipLWeights, "text_model");

            ClipTextEncoder clipG = new ClipTextEncoder(ClipTextEncoderConfig.SdxlClipG);
            clipG.LoadWeights(clipGWeights, "text_model");

            UNet unet = new UNet(UNetConfig.SdxlBase);
            unet.LoadWeights(unetWeights);

            VaeDecoder vaeDecoder = new VaeDecoder(VaeConfig.Sdxl);
            vaeDecoder.LoadWeights(vaeWeights);

            VaeEncoder vaeEncoder = LoaderVaeUtils.BuildEncoder(VaeConfig.Sdxl, vaeWeights, "SdxlRecipe");

            SdxlPipeline pipeline = new SdxlPipeline(context.Backend, clipL, clipG, unet, vaeDecoder, vaeEncoder)
            {
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
                CfgParallelBackend = context.CfgParallelBackend,
            };
            Logs.Info("[SdxlRecipe] SDXL ready.");
            return new SdxlRecipePipeline(pipeline, context.Backend, clipL, clipG, loraStack);
        }
        catch (Exception ex)
        {
            Logs.Error("[SdxlRecipe] Construction failed.", ex);
            loraStack?.Dispose();
            throw;
        }
    }
}
