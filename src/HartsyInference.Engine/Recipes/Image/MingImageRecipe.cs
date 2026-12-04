using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Ming-Image-0.2-Design text-to-image (milestone 1): the Z-Image DiT with zero-masked padding and a second caption
/// stream, the Ling-mini-2.0 text encoder (<see cref="HartsyInference.Engine.Features.MingTextEncoder"/>), and the 4-channel
/// Qwen-Image VAE. Packages resolve through <see cref="MingImagePackageResolver"/>, never the detector alone (bf16 builds are
/// not detected by keys). Text-to-image only: every other task and every upstream parameter the engine does not implement is
/// refused by name, see <see cref="RefuseUnsupported"/>.
/// <para>Defaults are upstream's <c>infer.py</c> text-to-image settings: 12 steps, CFG 1.0 (guidance off), 2048 px (1024 allowed).</para></summary>
public sealed class MingImageRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "ming-image";

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "ming-image", StringComparison.OrdinalIgnoreCase);

    /// <summary>No composition features in this milestone: the request's optional inputs are refused by name.</summary>
    public ImageFeatures Supports => ImageFeatures.None;

    /// <summary>Upstream text-to-image defaults (<c>infer.py</c>): 12 steps, guidance-free, 2048×2048.</summary>
    public ImageDefaults Defaults { get; } = new ImageDefaults { Steps = 12, CfgScale = 1.0f, Width = 2048, Height = 2048 };

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => MingImageVariants.Catalog;

    /// <summary>Declared from the recipe's own encoder construction (the Ling-mini-2.0 LLM takes plain text through a fixed
    /// chat template). No reviewed prompting guide exists yet, so no guide path is named.</summary>
    public PromptProfile? Prompt { get; } = new() { Kind = "image", Encoders = ["llm"], Format = "text" };

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        ResolvedModelVariant variant = context.ResolveVariant(MingImageVariants.Catalog);
        string? variantName = variant.Source == ModelVariantSource.Default ? null : variant.Variant.Id;

        // Side models resolve here (Construct is a sync seam). The text encoder honours the caller's Ling override.
        string textEncoderPath = context.Components?.Ling
            ?? ModelDownloader.EnsureSideModelAsync(SideModels.MingImageTextEncoder02Int8ConvRot, onProgress: null, context.Cancel)
                .GetAwaiter().GetResult();
        string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.MingImageVae, onProgress: null, context.Cancel)
            .GetAwaiter().GetResult();

        MingImagePackage package = MingImagePackageResolver.ResolveAsync(
            new MingImageRequest(context.CheckpointPath, variantName, textEncoderPath, vaePath), context.Cancel)
            .GetAwaiter().GetResult();
        MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage);
        Logs.Info($"[MingImageRecipe] {package.Release} {package.Capability} package; text encoder and VAE from the resolver.");

        return new MingImageRecipePipeline(package, context.Backend, context.TextEncoderBackendOrDefault,
            context.TransformerBackends.ToArray());
    }

    /// <summary>Refuses, by name, every request field and upstream parameter the Ming-Image pipeline does not apply. Throws
    /// <see cref="NotSupportedException"/> for the first one set; returns when the request is text-to-image as implemented.</summary>
    internal static void RefuseUnsupported(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!string.IsNullOrWhiteSpace(request.NegativePrompt))
            throw Refuse("a negative prompt: the negative conditioning is zeros in this milestone, and a prompt is not encoded for it");
        if (request.Sampler is not null) throw Refuse($"sampler '{request.Sampler}': Ming-Image runs the shared flow-match Euler schedule only");
        if (request.Scheduler is not null) throw Refuse($"scheduler '{request.Scheduler}': Ming-Image runs its dynamic-shift schedule only");
        if (request.SigmaShift is not null) throw Refuse("a sigma shift override: the shift comes from the token-count rule");
        if (request.SeamlessTiling is not null) throw Refuse("seamless tiling");
        if (request.VariationSeed is not null) throw Refuse("a variation seed");
        if (request.Loras is not null) throw Refuse("LoRA");
        if (request.ControlNets is { Count: > 0 }) throw Refuse("ControlNet");
        if (request.IpAdapter is not null) throw Refuse("IP-Adapter");
        if (request.Refiner is not null) throw Refuse("a refiner");
        if (request.Img2Img is not null) throw Refuse("img2img (image edit is a later milestone)");
        if (request.Inpaint is not null) throw Refuse("inpainting");
        if (request.Regional is not null) throw Refuse("regional prompting");
        if (request.ReferenceImages is { Count: > 0 }) throw Refuse("reference images (image edit is a later milestone)");
        if (request.Batch != 1) throw Refuse($"batch {request.Batch}: one image per request");
        if (request.RemoveBackground == true) throw Refuse("background removal (the RGBA output is the model's own alpha)");

        foreach (KeyValuePair<string, object> extra in request.Extra)
        {
            string key = extra.Key.ToLowerInvariant();
            if (key.Contains("audio", StringComparison.Ordinal)) throw Refuse($"audio input ('{extra.Key}')");
            if (key.Contains("edit", StringComparison.Ordinal)) throw Refuse($"image edit ('{extra.Key}')");
            if (key.Contains("layer", StringComparison.Ordinal)) throw Refuse($"Design-Layer decomposition ('{extra.Key}')");
            if (key == "image_gen_image_cfg" && !IsNumber(extra.Value, 1.0))
                throw Refuse("a non-default image_gen_image_cfg (only the text-to-image default of 1.0 is implemented)");
            if (key == "cfg_normalization" && !IsBool(extra.Value, false))
                throw Refuse("cfg_normalization (upstream default off; not implemented)");
            if (key == "cfg_truncation" && !IsNumber(extra.Value, 1.0))
                throw Refuse("a cfg_truncation other than 1.0 (not implemented)");
        }
    }

    private static NotSupportedException Refuse(string what) =>
        new($"Ming-Image does not support {what}. Remove it, or use a build and feature that implements it.");

    private static bool IsNumber(object value, double expected) =>
        value is IConvertible and not string && Convert.ToDouble(value, System.Globalization.CultureInfo.InvariantCulture) == expected;

    private static bool IsBool(object value, bool expected) => value is bool b && b == expected;
}
