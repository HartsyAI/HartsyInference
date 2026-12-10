using HartsyInference.Core.Logging;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using System.Globalization;
using System.Runtime.InteropServices;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

using HartsyInference.Engine.Features;
using HartsyInference.Engine.Variants;
using HartsyInference.Core.Runtime;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A constructed Qwen-Image pipeline driven against the native <see cref="ImageRequest"/>. <see cref="QwenImagePipeline"/> owns the text-encoder forward, so this only builds the templated Qwen token ids plus the prefix-drop indices and calls <see cref="QwenImagePipeline.GenerateFromTokens"/>. Mirrors the SwarmUI backend's <c>QwenImageLoader.Generate</c> drive path for both text-to-image and the Qwen-Image-Edit reference path (see <see cref="QwenImageEditConditioning"/>). Wraps the constructed Qwen-Image pipeline plus its components, taking ownership of every disposable.</summary>
public sealed partial class QwenImageRecipePipeline(QwenImagePipeline pipeline, Qwen3Tokenizer tokenizer,
    LlamaStyleEncoder textEncoder, QwenImageTransformer transformer, QwenImageVaeDecoder vae,
    QwenImageVaeEncoder? vaeEncoder, Qwen25VlMultimodalEncoder? multimodalEncoder,
    Qwen25VlVisionEncoder? visionEncoder, ResolvedModelVariant variant, bool refTimestepZero, List<IDisposable> loaders,
    IDisposable? ggufHandle, MergedLoraStack? loraStack = null) : IRecipePipeline
{
    /// <summary>The exact system prompt Qwen-Image conditions on (diffusers <c>QwenImagePipeline.prompt_template_encode</c>); its hidden states are dropped by the prefix-drop index.</summary>
    private const string QwenImageSystemPrompt =
        "system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, " +
        "spatial relationships of the objects and background:";

    /// <summary>diffusers truncates the templated sequence at 512 tokens.</summary>
    private const int MaxTokens = 512;


    private readonly QwenImagePipeline _pipeline = pipeline;
    private readonly Qwen3Tokenizer _tokenizer = tokenizer;
    private readonly LlamaStyleEncoder _textEncoder = textEncoder;
    private readonly QwenImageTransformer _transformer = transformer;
    private readonly QwenImageVaeDecoder _vae = vae;
    private readonly QwenImageVaeEncoder? _vaeEncoder = vaeEncoder;
    private readonly Qwen25VlMultimodalEncoder? _multimodalEncoder = multimodalEncoder;
    private readonly Qwen25VlVisionEncoder? _visionEncoder = visionEncoder;
    private readonly QwenImageEditTemplate? _editTemplate = QwenImageVariants.TemplateFor(variant);
    private readonly ResolvedModelVariant _variant = variant;
    private readonly bool _refTimestepZero = refTimestepZero;
    private readonly bool _layered = variant.Is(QwenImageVariants.Layered);
    private readonly List<IDisposable> _loaders = loaders;
    private int _disposed;
    private readonly IDisposable? _ggufHandle = ggufHandle;

    private readonly MergedLoraStack? _loraStack = loraStack;

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (_layered)
            return GenerateLayered(request, settings, progress, cancel);
        string prompt = request.Prompt;
        string negative = request.NegativePrompt ?? "";
        int steps = settings.Steps;
        float cfg = settings.CfgScale;

        // TODO(E-IMG-5): regional prompting is deferred — the SwarmUI loader resolved it from T2IParamInput too.
        // Reference routes the images to the in-context edit tokens, Denoise to the classic noised start; Auto follows
        // the variant (an Edit build edits an init image unless a mask asks for inpainting). Extra references force the
        // edit path — nothing else can consume more than one image — so an explicit denoise mode is refused rather
        // than silently dropping them.
        bool hasExtraReferences = request.ReferenceImages is { Count: > 0 };
        Img2ImgMode mode = request.Img2Img?.Mode ?? Img2ImgMode.Auto;
        if (_editTemplate is null && (hasExtraReferences || mode == Img2ImgMode.Reference))
        {
            throw new InvalidOperationException($"This checkpoint resolved as {_variant.Variant.DisplayName} "
                + $"({_variant.Source}: {_variant.Evidence}), a text-to-image model with no reference-edit conditioning. "
                + "If it is an Edit build, set its SwarmUI model class to Qwen Image Edit (Plus), or pass -m qwen-image:edit "
                + "(or :edit-plus); otherwise drop the reference images and use Img2Img.Mode Denoise.");
        }
        if (hasExtraReferences && mode == Img2ImgMode.Denoise)
        {
            throw new InvalidOperationException("Reference images are consumed by Qwen-Image-Edit conditioning, which has "
                + "no denoise-strength path. Set Img2Img.Mode to Reference or Auto, or drop the reference images.");
        }
        bool refEdit = hasExtraReferences || mode == Img2ImgMode.Reference
            || (mode == Img2ImgMode.Auto && _editTemplate is not null && request.Img2Img?.InitImage is not null && request.Inpaint is null);
        (int reqWidth, int reqHeight) = (settings.Width, settings.Height);
        using Img2ImgResolver.Img2ImgSpec? img2img = refEdit
            ? null : RecipeImg2ImgBinder.Resolve(request, reqWidth, reqHeight);
        // References carry their own aspect-preserving rescales (~1 MP for the VAE, the template's area for the vision tower), so they
        // deliberately bypass the img2img resolver's resize-to-output-size.
        using QwenImageEditConditioning.References? references = refEdit
            ? QwenImageEditConditioning.Resolve(_editTemplate!, request.Img2Img?.InitImage, request.ReferenceImages) : null;
        bool editVision = references is not null && _multimodalEncoder is not null;
        IReadOnlyList<int> visionTokens = references is not null ? CountVisionTokens(references) : [];
        // One tokenizer for the base ids and for every scheduled variant, so a variant cannot drift from the
        // template the base was built with — the edit path splices vision placeholders the plain path does not.
        WeightedTokenSequence Tokenize(string text) => editVision
            ? QwenImageEditConditioning.BuildTokens(_tokenizer, text, visionTokens, _editTemplate!).Tokens
            : EncodeWithTemplate(_tokenizer, text).tokens;
        // ImagesService now leaves <alternate:>/<fromto[N]:> raw for this recipe, so everything outside the
        // schedule builder needs them collapsed to their step-0 value or the literal tag text is tokenized as
        // prose. Same split SdxlRecipePipeline and Flux2RecipePipeline make, for the same reason.
        string flatPrompt = PromptTagFlattening.Flatten(prompt);
        string flatNegative = PromptTagFlattening.Flatten(negative);
        (WeightedTokenSequence promptTokens, int promptDrop) = editVision
            ? QwenImageEditConditioning.BuildTokens(_tokenizer, flatPrompt, visionTokens, _editTemplate!)
            : EncodeWithTemplate(_tokenizer, flatPrompt);
        (WeightedTokenSequence negTokens, int negDrop) = editVision
            ? QwenImageEditConditioning.BuildTokens(_tokenizer, flatNegative, visionTokens, _editTemplate!)
            : EncodeWithTemplate(_tokenizer, flatNegative);
        // Only the positive prompt schedules: SwarmUI's scheduling tags are emitted into the prompt the user
        // wrote, and the negative is a separate field it does not rewrite.
        ScheduledPrompt? promptSchedule = ScheduledPrompt.TryBuild(prompt, steps, Tokenize);

        using QwenImageControlNetResolver.ResolvedSpec? controlNets = QwenImageControlNetResolver.Resolve(
            request.ControlNets, reqWidth, reqHeight,
            static message => Logs.Info($"[Features][ControlNet] {message}"));
        TextToImageRequest inner = RecipeImg2ImgBinder.Apply(
            new TextToImageRequest
            {
                SigmaShift = RecipeRequestMapper.MapSigmaShift(request.SigmaShift),
                SeamlessTiling = request.SeamlessTiling,
                    VariationSeed = request.VariationSeed?.Seed ?? -1,
                    VariationSeedStrength = request.VariationSeed?.Strength ?? 0,
                Prompt = prompt,
                NegativePrompt = negative,
                Width = settings.Width,
                Height = settings.Height,
                Steps = steps,
                CfgScale = cfg,
                Seed = RecipeRequestMapper.MapSeed(request.Seed),
                // Routed through the resolver rather than read raw, so an unavailable sampler is refused by name here —
                // before the checkpoint loads — instead of deep inside the pipeline, or silently dropped.
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
            },
            img2img);

        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel, totalSteps: steps);

        (byte[] rgb, int outW, int outH, int usedSeed) = _pipeline.GenerateFromTokens(
            promptTokens.Tokens, negTokens.Tokens, inner, bridge,
            promptDropIndex: promptDrop, negativeDropIndex: negDrop,
            editRefImages: references?.Latent,
            editRefTimestepZero: references is not null && _refTimestepZero,
            editRefVisionImages: editVision ? references!.Vision : null,
            controlNets: controlNets?.Conditionings,
            promptWeights: promptTokens, negativeWeights: negTokens, promptSchedule: promptSchedule);

        return new ImageResult
        {
            Rgb = rgb,
            Width = outW,
            Height = outH,
            Seed = usedSeed,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "qwen-image",
                ["size"] = $"{outW}x{outH}",
                ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = steps.ToString(CultureInfo.InvariantCulture),
                ["cfg"] = cfg.ToString(CultureInfo.InvariantCulture),
            },
        };
    }

    /// <summary>Merged vision-token counts per reference, so the template can size its <c>&lt;|image_pad|&gt;</c> runs to what the tower will actually emit.</summary>
    private int[] CountVisionTokens(QwenImageEditConditioning.References references)
    {
        int[] counts = new int[references.Vision.Count];
        for (int i = 0; i < counts.Length; i++)
        {
            counts[i] = _multimodalEncoder!.CountImageTokens(references.Vision[i]);
        }
        return counts;
    }

    /// <summary>Builds the Qwen-Image templated token sequence (real length, no padding — the pipeline has no attention mask) plus the prefix-drop index: the count of leading system-block + user-header tokens whose hidden states the pipeline discards (diffusers' <c>prompt_template_encode_start_idx</c>). Special tokens are inserted by id; the prompt's text is tokenized per emphasis span so each id carries its own weight, and the template ids carry weight 1.</summary>
    internal static (WeightedTokenSequence tokens, int dropIndex) EncodeWithTemplate(Qwen3Tokenizer tokenizer, string prompt, int maxTokens = MaxTokens)
    {
        List<int> prefix = new List<int>(64);
        prefix.Add(Qwen3Tokenizer.ImStartId);
        prefix.AddRange(tokenizer.EncodeRaw(QwenImageSystemPrompt));
        prefix.Add(Qwen3Tokenizer.ImEndId);
        prefix.AddRange(tokenizer.EncodeRaw("\n"));
        prefix.Add(Qwen3Tokenizer.ImStartId);
        prefix.AddRange(tokenizer.EncodeRaw("user\n"));
        int dropIndex = prefix.Count;
        List<int> suffix = new List<int>(8);
        suffix.Add(Qwen3Tokenizer.ImEndId);
        suffix.AddRange(tokenizer.EncodeRaw("\n"));
        suffix.Add(Qwen3Tokenizer.ImStartId);
        suffix.AddRange(tokenizer.EncodeRaw("assistant\n"));
        WeightedTokenSequence sequence = WeightedTokenBuilder.Build(
            prompt, tokenizer.EncodeRaw, CollectionsMarshal.AsSpan(prefix), CollectionsMarshal.AsSpan(suffix));
        return (sequence.Truncate(maxTokens), dropIndex);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        // Every handle is released even if one throws; the LoRA stack goes last, it owns the merged weights.
        new CompositeDisposable([_pipeline, _tokenizer, _textEncoder, _transformer, _vae,
            _vaeEncoder, _visionEncoder, .. _loaders, _ggufHandle, _loraStack]).Dispose();
    }
}
