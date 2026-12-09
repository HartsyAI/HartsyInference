using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Imaging;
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
/// text encoding, the denoise loop, block streaming and the VAE running through the shared <see cref="QwenImagePipeline"/>.</summary>
public sealed partial class QwenImageRecipePipeline
{
    /// <summary>The prompt length the layered pipeline keeps (<c>max_sequence_length</c> 1024; the plain Qwen-Image path keeps 512).</summary>
    private const int LayeredMaxTokens = 1024;

    /// <summary>Upstream's negative prompt: one space. Classifier-free guidance needs a negative, and an absent one means this.</summary>
    private const string LayeredDefaultNegative = " ";

    private ImageResult GenerateLayered(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        (int layers, int resolution) = RefuseUnsupportedLayered(request);
        ImageData source = request.Img2Img?.InitImage
            ?? throw new InvalidOperationException("Qwen-Image-Layered decomposes an input image: pass one as the init image.");
        (int width, int height) = QwenImageLayered.Dimensions(resolution, source.Width, source.Height);

        // The prompt describes the whole image, hidden parts included; upstream captions an empty one with Qwen2.5-VL, which the engine
        // cannot generate yet, so an empty prompt is encoded as is, as ComfyUI's template does.
        string prompt = PromptTagFlattening.Flatten(request.Prompt ?? "");
        string negative = string.IsNullOrWhiteSpace(request.NegativePrompt) ? LayeredDefaultNegative : PromptTagFlattening.Flatten(request.NegativePrompt);
        (WeightedTokenSequence promptTokens, int promptDrop) = EncodeWithTemplate(_tokenizer, prompt, LayeredMaxTokens);
        (WeightedTokenSequence negTokens, int negDrop) = EncodeWithTemplate(_tokenizer, negative, LayeredMaxTokens);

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

        (_, int outW, int outH, int usedSeed) = _pipeline.GenerateFromTokens(
            promptTokens.Tokens, negTokens.Tokens, inner, bridge,
            promptDropIndex: promptDrop, negativeDropIndex: negDrop,
            editRefImages: [condition], layered: new QwenImageLayeredOptions(layers));

        IReadOnlyList<byte[]> rgba = _pipeline.LastLayers
            ?? throw new InvalidOperationException("The layered pipeline returned no layers.");
        List<ImageLayer> imageLayers = new(rgba.Count);
        for (int i = 0; i < rgba.Count; i++)
        {
            (byte[] rgb, byte[] alpha) = SplitRgba(rgba[i]);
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
                ["layers"] = layers.ToString(CultureInfo.InvariantCulture),
                ["resolution"] = resolution.ToString(CultureInfo.InvariantCulture),
            },
        });
    }

    /// <summary>Refuses, by name, every request field the layered path does not apply, and returns the layer count and resolution bucket.
    /// Throws <see cref="NotSupportedException"/> for the first one set.</summary>
    internal static (int Layers, int Resolution) RefuseUnsupportedLayered(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Img2Img?.InitImage is null)
            throw new InvalidOperationException("Qwen-Image-Layered decomposes an input image: pass one as the init image.");
        if (request.Inpaint is not null) throw Refuse("Inpaint", "inpainting");
        if (request.ReferenceImages is { Count: > 0 }) throw Refuse("ReferenceImages", "extra reference images (the input image is the only condition)");
        if (request.ControlNets is { Count: > 0 }) throw Refuse("ControlNets", "ControlNet");
        if (request.Loras is not null) throw Refuse("Loras", "LoRA");
        if (request.IpAdapter is not null) throw Refuse("IpAdapter", "IP-Adapter");
        if (request.Regional is not null) throw Refuse("Regional", "regional prompting");
        if (request.VariationSeed is not null) throw Refuse("VariationSeed", "a variation seed");
        if (request.SeamlessTiling is not null) throw Refuse("SeamlessTiling", "seamless tiling");
        if (request.Batch != 1) throw Refuse("Batch", $"batch {request.Batch}: one decomposition per request");

        double layersValue = RequestExtras.Number(request.Extra, RequestExtras.LayeredLayers, QwenImageLayered.DefaultLayers);
        if (layersValue < 1 || layersValue != Math.Floor(layersValue))
            throw new ArgumentOutOfRangeException(RequestExtras.LayeredLayers, layersValue, "The layer count must be a whole number of at least 1.");
        double resolutionValue = RequestExtras.Number(request.Extra, RequestExtras.LayeredResolution, QwenImageLayered.DefaultResolution);
        if (Array.IndexOf(QwenImageLayered.ResolutionBuckets, (int)resolutionValue) < 0 || resolutionValue != Math.Floor(resolutionValue))
            throw new ArgumentOutOfRangeException(RequestExtras.LayeredResolution, resolutionValue, "The resolution bucket must be 640 or 1024.");
        if (request.Extra.TryGetValue(RequestExtras.LayeredCfgNormalize, out object? normalize) && !MingImageRecipe.IsBool(normalize, false))
            throw Refuse(RequestExtras.LayeredCfgNormalize, "cfg_normalize (upstream default off; not implemented)");
        foreach (string key in request.Extra.Keys)
        {
            if (key is not (RequestExtras.LayeredLayers or RequestExtras.LayeredResolution or RequestExtras.LayeredCfgNormalize))
                throw Refuse($"Extra['{key}']", $"the parameter '{key}', which Qwen-Image-Layered does not read");
        }
        return ((int)layersValue, (int)resolutionValue);
    }

    private static NotSupportedException Refuse(string field, string what) =>
        new($"Qwen-Image-Layered does not support {what} ({field}). Remove it, or use a build and feature that implements it.");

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

    private static (byte[] Rgb, byte[] Alpha) SplitRgba(byte[] rgba)
    {
        int pixels = rgba.Length / 4;
        byte[] rgb = new byte[pixels * 3];
        byte[] alpha = new byte[pixels];
        for (int i = 0; i < pixels; i++)
        {
            rgb[i * 3] = rgba[i * 4];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
            alpha[i] = rgba[i * 4 + 3];
        }
        return (rgb, alpha);
    }
}
