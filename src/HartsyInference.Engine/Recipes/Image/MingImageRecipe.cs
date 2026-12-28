using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Ming-Image-0.2-Design text-to-image (milestone 1): the Z-Image DiT with zero-masked padding and a second caption
/// stream, the Ling-mini-2.0 text encoder (<see cref="HartsyInference.Engine.Features.MingTextEncoder"/>), and the 4-channel
/// Qwen-Image VAE. Packages resolve through <see cref="MingImagePackageResolver"/>, never the detector alone (bf16 builds are
/// not detected by keys). Text-to-image only: every other task and every upstream parameter the engine does not implement is
/// refused by name, see <see cref="RefuseUnsupported"/>.
/// <para>Defaults are upstream's <c>infer.py</c> text-to-image settings: 12 steps, CFG 1.0 (guidance off), 2048 px. Any width and
/// height with a ratio from 1:4 to 4:1 are accepted: the model generates at the table size of the nearest 1024 or 2048 bucket, and the
/// output is LANCZOS-resized to the requested size (<see cref="MingImageSizing"/>).</para></summary>
public sealed class MingImageRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "ming-image";

    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.ComponentPlacement | MemoryCapabilities.TextEncoderOnly;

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

        // Refuse what the DiT alone can settle before the pipeline exists: its capability, the task, and the placements. The side models
        // (the Ling encoder and the VAE) are fetched later, in Generate, after the request's own refusals and size check.
        MingImagePackageResolver.RequireSupported(
            MingImagePackageResolver.ResolveAsync(new MingImageRequest(context.CheckpointPath, variantName), context.Cancel)
                .GetAwaiter().GetResult(),
            MingImageTask.TextToImage);
        UnhonouredBackends.Refuse(context with { TextEncoderBackend = null }, "Ming-Image");

        return new MingImageRecipePipeline(context.CheckpointPath, variantName, context.Components?.Ling, context.Backend,
            context.TextEncoderBackendOrDefault, context.TransformerBackends.ToArray(), context.Components?.Vae)
        {
            HostMemoryProbe = context.HostMemoryProbe,
        };
    }

    /// <summary>The upstream parameters the engine implements at their default values, by the key a caller sends in
    /// <see cref="ImageRequest.Extra"/>.</summary>
    private static readonly HashSet<string> KnownExtraKeys = new(StringComparer.Ordinal)
    {
        "image_gen_image_cfg", "cfg_normalization", "cfg_truncation",
    };

    /// <summary>Refuses, by name, every request field, component and upstream parameter the Ming-Image pipeline does not apply, and
    /// every size whose ratio is outside 1:4 to 4:1. Accepts the defaults in the forms a caller can send them: a
    /// number, a boolean, a string, or a <see cref="JsonElement"/>. Throws <see cref="NotSupportedException"/> for the first one set.</summary>
    /// <param name="pinnedVae">The VAE build a request's VAE must be; null is <see cref="MingImageManifest.Vae"/>. A test passes a synthetic file's.</param>
    /// <returns>The path of the request's VAE, already checked to be the pinned build; null when the request names none.</returns>
    internal static string? RefuseUnsupported(ImageRequest request, MingImageFile? pinnedVae = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        // Text and sizes.
        if (!string.IsNullOrWhiteSpace(request.NegativePrompt))
            throw Refuse("NegativePrompt", "a negative prompt: the negative conditioning is zeros in this milestone, and a prompt is not encoded for it");
        if (request.Batch != 1) throw Refuse("Batch", $"batch {request.Batch}: one image per request");

        // Sampling. The solver is euler over the shift rule; an explicit euler is accepted as that solver.
        string? selection;
        try
        {
            selection = SamplingParamResolver.ResolveSchedulerName(request);
        }
        catch (NotSupportedException error)
        {
            throw Refuse("Sampler/Scheduler", $"sampler '{request.Sampler}' or schedule '{request.Scheduler}' ({error.Message})");
        }
        if (selection is not null && !string.Equals(selection.Trim(), "euler", StringComparison.OrdinalIgnoreCase))
            throw Refuse("Sampler/Scheduler", $"sampler or schedule '{selection}': Ming-Image runs euler over its shift rule only");
        if (request.SigmaShift is not null) throw Refuse("SigmaShift", "a sigma shift override: the shift comes from the token-count rule");
        if (request.Tcfg is not null) throw Refuse("Tcfg", "true CFG (Tcfg)");
        if (request.TrueCfgScale is not null) throw Refuse("TrueCfgScale", "a true CFG scale");
        if (request.CfgRescale is not null) throw Refuse("CfgRescale", "CFG rescale");
        if (request.FluxGuidance is not null) throw Refuse("FluxGuidance", "a Flux guidance value");
        if (request.EndStepsEarly is not null) throw Refuse("EndStepsEarly", "an early step end");
        if (request.ClipSkip is not null) throw Refuse("ClipSkip", "clip skip");
        if (request.InstructPix2PixCfg is not null) throw Refuse("InstructPix2PixCfg", "an instruct-pix2pix guidance value");
        if (request.SeamlessTiling is not null) throw Refuse("SeamlessTiling", "seamless tiling");
        if (request.VariationSeed is not null) throw Refuse("VariationSeed", "a variation seed");
        if (request.RemoveBackground == true) throw Refuse("RemoveBackground", "background removal (the RGBA output is the model's own alpha)");

        // Composition.
        if (request.Loras is not null) throw Refuse("Loras", "LoRA");
        if (request.ControlNets is { Count: > 0 }) throw Refuse("ControlNets", "ControlNet");
        if (request.IpAdapter is not null) throw Refuse("IpAdapter", "IP-Adapter");
        if (request.Refiner is not null) throw Refuse("Refiner", "a refiner");
        if (request.Img2Img is not null) throw Refuse("Img2Img", "img2img (image edit is a later milestone)");
        if (request.Inpaint is not null) throw Refuse("Inpaint", "inpainting");
        if (request.Regional is not null) throw Refuse("Regional", "regional prompting");
        if (request.ReferenceImages is { Count: > 0 }) throw Refuse("ReferenceImages", "reference images (image edit is a later milestone)");

        // Components: the Ling text encoder and the pinned VAE are the placements this recipe reads.
        string? acceptedVae = null;
        ComponentOverrides? components = request.Components;
        if (components is not null)
        {
            if (components.Vae is not null) acceptedVae = PinnedVaeOverride(components.Vae, pinnedVae ?? MingImageManifest.Vae, cancel);
            if (components.Qwen is not null) throw Refuse("Components.Qwen", "a Qwen text encoder (Ming-Image uses Ling)");
            if (components.Llama is not null) throw Refuse("Components.Llama", "a Llama text encoder (Ming-Image uses Ling)");
            if (components.Gemma is not null) throw Refuse("Components.Gemma", "a Gemma text encoder (Ming-Image uses Ling)");
            if (components.TextEncoderVision is not null) throw Refuse("Components.TextEncoderVision", "a vision tower (image input is a later milestone)");
            if (components.T5Xxl is not null || components.ClipL is not null || components.ClipG is not null || components.ClipVision is not null
                || components.VideoVae is not null || components.AudioVae is not null)
                throw Refuse("Components", "a component override this recipe does not use");
        }

        // Upstream parameters carried in Extra. Known keys must hold their defaults; anything else is refused by its key.
        foreach (KeyValuePair<string, object> extra in request.Extra)
        {
            if (!KnownExtraKeys.Contains(extra.Key))
                throw Refuse($"Extra['{extra.Key}']", $"the upstream parameter '{extra.Key}', which this recipe does not implement");
            switch (extra.Key)
            {
                case "image_gen_image_cfg":
                    if (!IsNumber(extra.Value, 1.0)) throw Refuse("Extra['image_gen_image_cfg']", "a non-default image_gen_image_cfg (only 1.0 is implemented)");
                    break;
                case "cfg_normalization":
                    if (!IsBool(extra.Value, false)) throw Refuse("Extra['cfg_normalization']", "cfg_normalization (upstream default off; not implemented)");
                    break;
                case "cfg_truncation":
                    if (!IsNumber(extra.Value, 1.0)) throw Refuse("Extra['cfg_truncation']", "a cfg_truncation other than 1.0 (not implemented)");
                    break;
            }
        }
        return acceptedVae;
    }

    /// <summary>Accepts a caller's VAE only when it is the pinned Ming-Image VAE: found under the models root's VAE folder or as a path, of
    /// the pinned size, and with the pinned SHA-256. Any other file is refused by name. The size is checked before any hash is read, so a
    /// file of another size costs nothing. <paramref name="pinned"/> is <see cref="MingImageManifest.Vae"/> in production; a test passes a
    /// synthetic file's size and hash through it.</summary>
    /// <returns>The resolved path of the accepted file.</returns>
    /// <exception cref="NotSupportedException">The file is missing, of another size, or of another SHA-256; the message names it.</exception>
    internal static string PinnedVaeOverride(string nameOrPath, MingImageFile pinned, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(pinned);
        string? path = ModelFileLocator.Find(nameOrPath, "VAE");
        if (path is null)
            throw Refuse("Components.Vae", $"a VAE override '{nameOrPath}' that is not found (give a path, or a name under the models root's VAE folder)");

        string name = Path.GetFileName(path);
        long bytes = new FileInfo(path).Length;
        if (bytes != pinned.Bytes)
            throw Refuse("Components.Vae", $"a VAE override '{name}' of {bytes} bytes: only the pinned Ming-Image VAE is accepted "
                + $"({pinned.Bytes} bytes, SHA-256 {pinned.Sha256})");

        cancel.ThrowIfCancellationRequested();
        string actual = VideoCheckpointHashCache.GetSha256Async(path, cancel).GetAwaiter().GetResult();
        if (!string.Equals(actual, pinned.Sha256, StringComparison.OrdinalIgnoreCase))
            throw Refuse("Components.Vae", $"a VAE override '{name}' whose SHA-256 is {actual}, not the pinned Ming-Image VAE's {pinned.Sha256}");
        return path;
    }

    private static NotSupportedException Refuse(string field, string what) => RgbaRecipeSupport.Refuse("Ming-Image", field, what);

    /// <summary>True when <paramref name="value"/> is a number equal to <paramref name="expected"/>, in any form a caller sends:
    /// a boxed number, a string, or a <see cref="JsonElement"/>.</summary>
    internal static bool IsNumber(object? value, double expected) => value switch
    {
        JsonElement { ValueKind: JsonValueKind.Number } element => element.TryGetDouble(out double d) && d == expected,
        JsonElement { ValueKind: JsonValueKind.String } element => double.TryParse(element.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double s) && s == expected,
        string text => double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double s) && s == expected,
        IConvertible and not string and not bool => Convert.ToDouble(value, CultureInfo.InvariantCulture) == expected,
        _ => false,
    };

    /// <summary>True when <paramref name="value"/> is the boolean <paramref name="expected"/>, in any form a caller sends.</summary>
    internal static bool IsBool(object? value, bool expected) => value switch
    {
        bool b => b == expected,
        JsonElement { ValueKind: JsonValueKind.True } => expected,
        JsonElement { ValueKind: JsonValueKind.False } => !expected,
        string text => bool.TryParse(text, out bool parsed) && parsed == expected,
        JsonElement { ValueKind: JsonValueKind.String } element => bool.TryParse(element.GetString(), out bool p) && p == expected,
        _ => false,
    };
}
