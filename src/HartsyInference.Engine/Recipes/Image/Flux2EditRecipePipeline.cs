using System.Globalization;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Tokenizers;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A constructed FLUX.2 Klein 9B or Open Vision Banana pipeline driven against the native <see cref="ImageRequest"/>. Without a
/// <see cref="PromptTokenizer"/> (Open Vision Banana) the prompt names the task and reaches the text encoder <b>verbatim</b> (no emphasis,
/// prompt-tag or region parsing: the task prompts carry parentheses, brackets and braces that grammar would rewrite).
/// One photo, the init image in <see cref="Img2ImgMode.Reference"/>
/// or the first of <see cref="ImageRequest.ReferenceImages"/>, is the reference the answer is painted for; without one it is
/// plain text-to-image. Guidance is true CFG against the empty prompt, as diffusers' Klein pipeline runs it. Owns every
/// disposable it is handed.</summary>
public sealed class Flux2EditRecipePipeline(Flux2EditPipeline pipeline, Qwen3Tokenizer tokenizer, string variantId,
    LlamaStyleEncoder encoder, List<IDisposable> loaders, IDisposable? checkpoint = null, MergedLoraStack? loraStack = null) : IRecipePipeline
{
    /// <summary>The text encoder build this pipeline was loaded with and why (<see cref="SideModelSelection.Describe"/>), written to
    /// each result's <c>text_encoder_build</c> metadata; null for a variant whose encoder has one build.</summary>
    public string? TextEncoderBuild { get; init; }

    /// <summary>The build's name in messages and refusals.</summary>
    public string Family { get; init; } = "Open Vision Banana";

    /// <summary>The weighted tokenizer an ordinary prompt goes through (Klein 9B); null sends the prompt to the encoder verbatim. Set, it
    /// also means a negative prompt is ordinary CFG rather than something the model was never trained with. Borrowed.</summary>
    public Flux2PromptTokenizer? PromptTokenizer { get; init; }

    /// <summary>One reference photo. Only the count is a policy here: the size and crop follow diffusers' Klein pipeline in
    /// <see cref="ReferenceSize"/> and <see cref="ToReferenceTensor"/>, not <see cref="ReferenceImageResolver"/>'s rounding.</summary>
    public static ReferenceImagePolicy ReferencePolicy { get; } = new()
    {
        MaxReferences = 1,
        LatentMultiple = 16,
        Overflow = ReferenceOverflow.Refuse,
    };

    /// <summary>The length every prompt is padded to (diffusers' <c>max_sequence_length</c>), so the text tokens of every forward.</summary>
    public const int PromptTokens = Flux2Recipe.QwenPromptTokens;

    /// <summary>The pixel area diffusers caps an input photo at before the VAE.</summary>
    public const int ReferenceArea = 1024 * 1024;

    /// <summary>The photo's size after diffusers' area cap: above one megapixel it is scaled to that area
    /// (<c>int(side * sqrt(area / (w*h)))</c>, truncating); otherwise unchanged.</summary>
    public static (int Width, int Height) CappedSize(int width, int height)
    {
        if ((long)width * height <= ReferenceArea)
            return (width, height);
        double scale = Math.Sqrt(ReferenceArea / ((double)width * height));
        return ((int)(width * scale), (int)(height * scale));
    }

    /// <summary>The size diffusers' <c>Flux2KleinPipeline</c> feeds the VAE: the area-capped size with each side floored to a
    /// multiple of 16.</summary>
    public static (int Width, int Height) ReferenceSize(int width, int height)
    {
        (int w, int h) = CappedSize(width, height);
        return (w / 16 * 16, h / 16 * 16);
    }

    /// <summary>diffusers' <c>VaeImageProcessor._resize_and_crop</c> geometry for a <paramref name="srcWidth"/>×<paramref name="srcHeight"/>
    /// image into a <paramref name="width"/>×<paramref name="height"/> box: the image is resized so it covers the box (integer
    /// floor division for the free side) and pasted centred at <c>(width//2 - w//2, height//2 - h//2)</c>, so a negative offset
    /// is the amount cropped off the leading edge.</summary>
    public static (int ScaledWidth, int ScaledHeight, int OffsetX, int OffsetY) CoverGeometry(int srcWidth, int srcHeight, int width, int height)
    {
        // ratio > src_ratio  <=>  width * srcHeight > srcWidth * height, in exact integers.
        bool wider = (long)width * srcHeight > (long)srcWidth * height;
        int scaledWidth = wider ? width : (int)((long)srcWidth * height / srcHeight);
        int scaledHeight = !wider ? height : (int)((long)srcHeight * width / srcWidth);
        return (scaledWidth, scaledHeight, width / 2 - scaledWidth / 2, height / 2 - scaledHeight / 2);
    }

    /// <summary>The photo as the VAE reads it: area-capped with Lanczos, then resized and centre-cropped to the 16-multiple size
    /// by <see cref="CoverGeometry"/> (Lanczos again), RGB in [-1, 1].</summary>
    public static Tensor ToReferenceTensor(ImageData photo)
    {
        ArgumentNullException.ThrowIfNull(photo);
        (int width, int height) = ReferenceSize(photo.Width, photo.Height);
        if (width < 16 || height < 16)
            throw new ArgumentException(
                $"A FLUX.2 reference edit needs a photo of at least 16 pixels a side; got {photo.Width}x{photo.Height}.", nameof(photo));
        ImageData image = photo;
        (int cappedWidth, int cappedHeight) = CappedSize(photo.Width, photo.Height);
        if (cappedWidth != photo.Width || cappedHeight != photo.Height)
            image = new ImageData { Rgb = FeatureImaging.ResizeRgb24Lanczos(photo, cappedWidth, cappedHeight), Width = cappedWidth, Height = cappedHeight };
        if (image.Width != width || image.Height != height)
        {
            (int scaledWidth, int scaledHeight, int offsetX, int offsetY) = CoverGeometry(image.Width, image.Height, width, height);
            byte[] scaled = scaledWidth == image.Width && scaledHeight == image.Height
                ? image.Rgb : FeatureImaging.ResizeRgb24Lanczos(image, scaledWidth, scaledHeight);
            byte[] cropped = new byte[(long)width * height * 3];
            for (int y = 0; y < height; y++)
            {
                int sy = y - offsetY;
                if ((uint)sy >= (uint)scaledHeight)
                    continue;
                for (int x = 0; x < width; x++)
                {
                    int sx = x - offsetX;
                    if ((uint)sx < (uint)scaledWidth)
                        Buffer.BlockCopy(scaled, (sy * scaledWidth + sx) * 3, cropped, (y * width + x) * 3, 3);
                }
            }
            image = new ImageData { Rgb = cropped, Width = width, Height = height };
        }
        return FeatureImaging.RgbToTensorMinusOneOne(image.Rgb, width, height);
    }

    private readonly Flux2EditPipeline _pipeline = pipeline;
    private readonly Qwen3Tokenizer _tokenizer = tokenizer;
    private readonly string _variantId = variantId;
    private readonly LlamaStyleEncoder _encoder = encoder;
    private readonly List<IDisposable> _loaders = loaders;
    private readonly IDisposable? _checkpoint = checkpoint;
    private readonly MergedLoraStack? _loraStack = loraStack;
    private int _disposed;

    /// <summary>The pipeline this wraps, for the real-weight parity harness that drives its stages one at a time.</summary>
    internal Flux2EditPipeline Pipeline => _pipeline;

    /// <summary>The prompt's token ids exactly as Qwen3's chat template renders them (<c>enable_thinking=False</c> as diffusers calls it, which renders Qwen3's empty think block after the assistant turn), right-padded to 512, and the real length the encoder masks to. No weighting grammar runs.</summary>
    public IrisZPrompt Tokenize(string prompt)
    {
        (int[] ids, int realLength) = _tokenizer.EncodeChatWithLength(prompt);
        return new IrisZPrompt(ids, realLength < ids.Length ? realLength : 0);
    }

    /// <summary>Why a prompt with <c>&lt;region:&gt;</c> or <c>&lt;object:&gt;</c> parts cannot run here, or null when it has none.</summary>
    internal static string? RegionRefusal(string family, string prompt) => RegionalPromptResolver.HasRegionParts(prompt)
        ? $"{family} has no regional prompting; remove the <region:>/<object:> parts from the prompt." : null;

    /// <summary>The prompt through <see cref="PromptTokenizer"/>: the same template and padding as <see cref="Tokenize"/>, with the per-token
    /// weights when any differ from 1.</summary>
    internal IrisZPrompt TokenizeWeighted(string prompt)
    {
        if (PromptTokenizer is null)
            return Tokenize(prompt);
        (WeightedTokenSequence tokens, int realLength) = PromptTokenizer.TokenizeWithLength(prompt);
        return new IrisZPrompt(tokens.Tokens, realLength < tokens.Tokens.Length ? realLength : 0, tokens.IsUniformlyUnweighted ? null : tokens);
    }

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        bool guided = CfgHelper.IsGuidanceActive(settings.CfgScale);
        bool negativeGiven = !string.IsNullOrWhiteSpace(request.NegativePrompt);
        if (negativeGiven && PromptTokenizer is null)
        {
            throw new NotSupportedException(
                $"{Family} guides against the empty prompt, as it was trained and as diffusers runs it; a negative prompt is not part of the model.");
        }
        if (request.Img2Img is { Mode: Img2ImgMode.Denoise })
        {
            throw new NotSupportedException(
                $"{Family} has no strength-based image-to-image. Pass the photo as a reference ({nameof(Img2ImgMode)}.{nameof(Img2ImgMode.Reference)} "
                + $"or {nameof(ImageRequest.ReferenceImages)}); it edits that photo by the prompt.");
        }
        // A task prompt is verbatim text, but in an ordinary one the tag would reach the encoder as prose.
        if (PromptTokenizer is not null && RegionRefusal(Family, request.Prompt) is { } refusal)
            throw new NotSupportedException(refusal);
        if (string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException($"{Family} needs a prompt.", nameof(request));
        if (negativeGiven && !guided)
            Logs.Info($"[{Family}] the negative prompt is not used at CFG {settings.CfgScale}: there is no guidance pass to read it.");

        IReadOnlyList<ImageData> ordered = ReferenceImageResolver.Collect(
            request.Img2Img is { Mode: Img2ImgMode.Reference } ? request.Img2Img.InitImage : null,
            request.ReferenceImages, ReferencePolicy, Family);
        List<Tensor> references = new(ordered.Count);
        try
        {
            if (ordered.Count > 0 && (request.Width is not null || request.Height is not null))
                Logs.Info($"[{Family}] the output is the reference photo's size; the requested {request.Width}x{request.Height} is not used, as in diffusers.");
            foreach (ImageData photo in ordered) references.Add(ToReferenceTensor(photo));
            (int width, int height) = references.Count == 0
                ? (settings.Width / 16 * 16, settings.Height / 16 * 16)
                : ((int)references[0].Shape[3], (int)references[0].Shape[2]);
            IrisZPrompt prompt = TokenizeWeighted(request.Prompt);
            // diffusers guides against the empty prompt; a Klein request may name another.
            IrisZPrompt? negative = guided ? TokenizeWeighted(negativeGiven ? request.NegativePrompt! : "") : null;
            TextToImageRequest inner = new()
            {
                Prompt = request.Prompt,
                Width = width,
                Height = height,
                Steps = settings.Steps,
                CfgScale = settings.CfgScale,
                Seed = RecipeRequestMapper.MapSeed(request.Seed),
                SigmaShift = RecipeRequestMapper.MapFluxMaxShift(request.SigmaShift),
                // Resolved rather than read raw, so an unavailable sampler is refused by name before sampling starts.
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
            };
            (byte[] rgb, int outW, int outH, int usedSeed) = _pipeline.Edit(prompt, negative, references, inner,
                RecipeProgressAdapter.Create(progress, cancel));
            return new ImageResult
            {
                Rgb = rgb,
                Width = outW,
                Height = outH,
                Seed = usedSeed,
                Meta = Flux2Recipe.WithTextEncoderBuild(TextEncoderBuild, new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                {
                    ["arch"] = "flux2",
                    ["variant"] = _variantId,
                    ["size"] = $"{outW}x{outH}",
                    ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
                    ["steps"] = settings.Steps.ToString(CultureInfo.InvariantCulture),
                    ["cfg"] = settings.CfgScale.ToString(CultureInfo.InvariantCulture),
                    ["references"] = references.Count.ToString(CultureInfo.InvariantCulture),
                }),
            };
        }
        finally
        {
            foreach (Tensor reference in references) reference.Dispose();
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        // Every handle is released even if one throws; the LoRA stack goes last, it owns the merged weights.
        new CompositeDisposable([_pipeline, _tokenizer, _encoder, .. _loaders, _checkpoint, _loraStack]).Dispose();
    }
}
