using System.Globalization;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>The Qwen-Image-Layered path of <see cref="QwenImageRecipePipeline"/>: the init image is the condition, the result is
/// <see cref="ImageResult.Layers"/>. Mirrors diffusers' <c>QwenImageLayeredPipeline.__call__</c> (see <see cref="QwenImageLayered"/>), with the
/// text encoding, the denoise loop, block streaming and the VAE running through the shared <see cref="QwenImagePipeline"/>.
/// <para><b>Known difference from upstream:</b> with an empty prompt upstream captions the image with Qwen2.5-VL generation
/// (<c>get_image_caption</c>); the engine has no vision-language generation, so an empty prompt is encoded as is, which is what ComfyUI's
/// workflow does. The result can differ from upstream's. Describe the image in the prompt (hidden parts included) to match upstream's
/// behaviour; every empty-prompt request logs a warning saying so.</para></summary>
public sealed partial class QwenImageRecipePipeline
{
    /// <summary>Upstream's negative prompt: one space. Classifier-free guidance needs a negative, and an absent one means this.</summary>
    private const string LayeredDefaultNegative = " ";

    private ImageResult GenerateLayered(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        (int layers, int resolution, bool cfgNormalize) = RefuseUnsupportedLayered(request);
        ImageData source = request.Img2Img!.InitImage;
        (int width, int height) = QwenImageLayered.Dimensions(resolution, source.Width, source.Height);

        // The prompt describes the whole image, hidden parts included.
        if (string.IsNullOrWhiteSpace(request.Prompt))
        {
            Logs.Warning("[QwenImageRecipe] Qwen-Image-Layered got an empty prompt. Upstream captions the image with Qwen2.5-VL in that case; the engine cannot "
                + "generate text with the vision-language model yet, so the empty prompt is encoded as is (ComfyUI's behaviour). The layers can differ from "
                + "upstream's: describe the image, including parts hidden behind objects, in the prompt for the intended result.");
        }
        string prompt = PromptTagFlattening.Flatten(request.Prompt ?? "");
        string negative = string.IsNullOrWhiteSpace(request.NegativePrompt) ? LayeredDefaultNegative : PromptTagFlattening.Flatten(request.NegativePrompt);
        (WeightedTokenSequence promptTokens, int promptDrop) = EncodeWithTemplate(_tokenizer, prompt);
        (WeightedTokenSequence negTokens, int negDrop) = EncodeWithTemplate(_tokenizer, negative);

        using Tensor condition = ConditionImage(source, width, height);
        TextToImageRequest inner = new()
        {
            SigmaShift = RecipeRequestMapper.MapSigmaShift(request.SigmaShift),
            Prompt = prompt,
            NegativePrompt = negative,
            Width = width,
            Height = height,
            Steps = settings.Steps,
            CfgScale = settings.CfgScale,
            Seed = RecipeRequestMapper.MapSeed(request.Seed),
            Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
        };
        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel, totalSteps: settings.Steps);

        QwenImageLayeredOptions options = new(layers);
        (_, int outW, int outH, int usedSeed) = _pipeline.GenerateFromTokens(
            promptTokens.Tokens, negTokens.Tokens, inner, bridge,
            promptDropIndex: promptDrop, negativeDropIndex: negDrop,
            editRefImages: [condition], layered: options, cfgNormalize: cfgNormalize);

        List<ImageLayer> imageLayers = new(options.Result.Count);
        for (int i = 0; i < options.Result.Count; i++)
        {
            (byte[] rgb, byte[] alpha) = RgbaRecipeSupport.SplitRgba(options.Result[i]);
            imageLayers.Add(new ImageLayer { Index = i, Rgb = rgb, Alpha = alpha, Width = outW, Height = outH });
        }
        // The service recomputes the composite from the layers; the first layer stands in until then.
        return LayeredImage.WithComposite(new ImageResult
        {
            Rgb = imageLayers[0].Rgb,
            Alpha = imageLayers[0].Alpha,
            Width = outW,
            Height = outH,
            Seed = usedSeed,
            Layers = imageLayers,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "qwen-image-layered",
                ["size"] = $"{outW}x{outH}",
                ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = settings.Steps.ToString(CultureInfo.InvariantCulture),
                ["cfg"] = settings.CfgScale.ToString(CultureInfo.InvariantCulture),
                ["cfg_normalize"] = cfgNormalize ? "true" : "false",
                ["layers"] = layers.ToString(CultureInfo.InvariantCulture),
                ["resolution"] = resolution.ToString(CultureInfo.InvariantCulture),
            },
        });
    }

    /// <summary>Refuses, by name, every request field the layered path does not apply, and returns the layer count, the resolution bucket and
    /// whether to normalize the guided prediction. Throws <see cref="NotSupportedException"/> for the first unsupported field set.</summary>
    /// <remarks><c>cfg_normalize</c> defaults to on: the model card's example sets it, and ComfyUI's template leaves it off only because its
    /// node has no such switch. <c>layered.cfg_normalize = false</c> turns it off, which is the pipeline function's own default.</remarks>
    internal static (int Layers, int Resolution, bool CfgNormalize) RefuseUnsupportedLayered(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Img2Img?.InitImage is null)
            throw new InvalidOperationException("Qwen-Image-Layered decomposes an input image: pass one as the init image.");
        // The init image is the condition, not a noised start: no strength, no reference mode.
        if (Math.Abs(request.Img2Img.Creativity - 0.6) > 1e-9)
            throw Refuse("Img2Img.Creativity", "an img2img strength: the input image is the condition, not a noised start");
        if (request.Img2Img.Mode == Img2ImgMode.Reference) throw Refuse("Img2Img.Mode", "reference mode");
        if (request.Inpaint is not null) throw Refuse("Inpaint", "inpainting");
        if (request.ReferenceImages is { Count: > 0 }) throw Refuse("ReferenceImages", "extra reference images (the input image is the only condition)");

        // Guidance and sampling: classifier-free guidance with a negative prompt is the whole recipe.
        if (request.Tcfg is not null) throw Refuse("Tcfg", "true CFG (Tcfg)");
        if (request.TrueCfgScale is not null) throw Refuse("TrueCfgScale", "a true CFG scale (CfgScale is already true CFG here)");
        if (request.CfgRescale is not null) throw Refuse("CfgRescale", "CFG rescale");
        if (request.FluxGuidance is not null) throw Refuse("FluxGuidance", "a Flux guidance value");
        if (request.EndStepsEarly is not null) throw Refuse("EndStepsEarly", "an early step end");
        if (request.ClipSkip is not null) throw Refuse("ClipSkip", "clip skip");
        if (request.InstructPix2PixCfg is not null) throw Refuse("InstructPix2PixCfg", "an instruct-pix2pix guidance value");
        if (request.SeamlessTiling is not null) throw Refuse("SeamlessTiling", "seamless tiling");
        if (request.VariationSeed is not null) throw Refuse("VariationSeed", "a variation seed");
        if (request.Batch != 1) throw Refuse("Batch", $"batch {request.Batch}: one decomposition per request");

        // Composition.
        if (request.Loras is not null) throw Refuse("Loras", "LoRA");
        if (request.ControlNets is { Count: > 0 }) throw Refuse("ControlNets", "ControlNet");
        if (request.IpAdapter is not null) throw Refuse("IpAdapter", "IP-Adapter");
        if (request.Refiner is not null) throw Refuse("Refiner", "a refiner");
        if (request.Regional is not null) throw Refuse("Regional", "regional prompting");

        // Components: the recipe resolves its own VAE (the RGBA one) and text encoder; an override is not honoured, so it is refused rather than ignored.
        ComponentOverrides? components = request.Components;
        if (components is not null)
        {
            if (components.Vae is not null) throw Refuse("Components.Vae", "a VAE override (the RGBA layered VAE is resolved by the recipe)");
            if (components.Qwen is not null) throw Refuse("Components.Qwen", "a Qwen text encoder override");
            if (components.Llama is not null) throw Refuse("Components.Llama", "a Llama text encoder (Qwen-Image-Layered uses Qwen2.5-VL)");
            if (components.Gemma is not null) throw Refuse("Components.Gemma", "a Gemma text encoder (Qwen-Image-Layered uses Qwen2.5-VL)");
            if (components.TextEncoderVision is not null) throw Refuse("Components.TextEncoderVision", "a vision tower (the layered text path is text only)");
            if (components.T5Xxl is not null || components.ClipL is not null || components.ClipG is not null || components.ClipVision is not null
                || components.VideoVae is not null || components.AudioVae is not null)
                throw Refuse("Components", "a component override this recipe does not use");
        }

        double layersValue = RequestExtras.Number(request.Extra, RequestExtras.LayeredLayers, QwenImageLayered.DefaultLayers);
        if (layersValue < 1 || layersValue != Math.Floor(layersValue))
            throw new ArgumentOutOfRangeException(RequestExtras.LayeredLayers, layersValue, "The layer count must be a whole number of at least 1.");
        double resolutionValue = RequestExtras.Number(request.Extra, RequestExtras.LayeredResolution, QwenImageLayered.DefaultResolution);
        if (Array.IndexOf(QwenImageLayered.ResolutionBuckets, (int)resolutionValue) < 0 || resolutionValue != Math.Floor(resolutionValue))
            throw new ArgumentOutOfRangeException(RequestExtras.LayeredResolution, resolutionValue, "The resolution bucket must be 640 or 1024.");
        bool cfgNormalize = RequestExtras.Bool(request.Extra, RequestExtras.LayeredCfgNormalize, true);
        foreach (string key in request.Extra.Keys)
        {
            if (key is not (RequestExtras.LayeredLayers or RequestExtras.LayeredResolution or RequestExtras.LayeredCfgNormalize))
                throw Refuse($"Extra['{key}']", $"the parameter '{key}', which Qwen-Image-Layered does not read");
        }
        return ((int)layersValue, (int)resolutionValue, cfgNormalize);
    }

    private static NotSupportedException Refuse(string field, string what) => RgbaRecipeSupport.Refuse("Qwen-Image-Layered", field, what);

    /// <summary>The condition tensor <c>[1, 4, H, W]</c> in <c>[-1, 1]</c>: the input image as RGBA (opaque when it has no alpha), resized with PIL's LANCZOS
    /// as <c>VaeImageProcessor.resize</c> does, then normalized as <c>preprocess</c> does.</summary>
    internal static Tensor ConditionImage(ImageData source, int width, int height)
    {
        int pixels = source.Width * source.Height;
        byte[] rgba = new byte[pixels * 4];
        for (int i = 0; i < pixels; i++)
        {
            rgba[i * 4] = source.Rgb[i * 3];
            rgba[i * 4 + 1] = source.Rgb[i * 3 + 1];
            rgba[i * 4 + 2] = source.Rgb[i * 3 + 2];
            rgba[i * 4 + 3] = source.HasAlpha ? source.Alpha![i] : (byte)255;
        }
        byte[] resized = source.Width == width && source.Height == height
            ? rgba : PilRgba.ResizeLanczos(rgba, source.Width, source.Height, width, height);

        Tensor tensor = new(new TensorShape(1, 4, height, width), DType.F32);
        Span<float> planes = tensor.AsSpan<float>();
        int plane = width * height;
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < 4; c++)
                planes[c * plane + i] = resized[i * 4 + c] / 127.5f - 1.0f;
        }
        return tensor;
    }
}
