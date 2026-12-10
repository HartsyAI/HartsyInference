using System.Globalization;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A constructed FLUX.3 Klein pipeline driven against the native <see cref="ImageRequest"/>: renders the
/// Qwen3-VL chat template (no think block) right-padded to a multiple of 80, turns regional prompt parts into the
/// model's layout table, prepares reference images as BFL does (<see cref="Flux3References"/>) in <c>&lt;ref_image_N&gt;</c>
/// order (the init image first when <see cref="Img2ImgMode.Reference"/> asks for it), and calls <see cref="Flux3Pipeline.Generate"/>.
/// Owns every disposable the recipe created.</summary>
public sealed class Flux3RecipePipeline(Flux3Pipeline pipeline, Qwen3Tokenizer tokenizer, Flux3Config config,
    ResolvedModelVariant variant, IReadOnlyList<IDisposable> owned) : IRecipePipeline
{
    private readonly Flux3Pipeline _pipeline = pipeline;
    private readonly Qwen3Tokenizer _tokenizer = tokenizer;
    private readonly Flux3Config _config = config;
    private readonly ResolvedModelVariant _variant = variant;
    private readonly IReadOnlyList<IDisposable> _owned = owned;
    private int _disposed;

    /// <inheritdoc/>
    public (int Width, int Height)? DefaultSize(ImageRequest request) => Flux3References.OutputSize(request);

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancel.ThrowIfCancellationRequested();
        int steps = settings.Steps;
        float cfg = _config.FlowMap ? 1f : settings.CfgScale;
        Img2ImgMode mode = request.Img2Img?.Mode ?? Img2ImgMode.Auto;
        bool initIsReference = mode == Img2ImgMode.Reference && request.Img2Img is not null;
        if (initIsReference && request.Inpaint is not null)
        {
            throw new InvalidOperationException("FLUX.3 cannot inpaint an init image sent in Reference mode: it conditions "
                + "on the image instead of denoising it, so the mask would be ignored. Use Auto or Denoise mode to inpaint.");
        }
        Flux3References.Prepared references = Flux3References.Prepare(Flux3References.Collect(request));
        (int width, int height, (int X, int Y, int Width, int Height)? crop) = references.Canvas(request, settings.Width, settings.Height);

        (string prompt, string? layoutTable) = LayoutPromptBuilder.Split(PromptTagFlattening.Flatten(request.Prompt));
        Flux3PromptTokens promptTokens = Tokenize(prompt, layoutTable);
        Flux3PromptTokens? negativeTokens = cfg > 1f
            ? Tokenize(PromptTagFlattening.Flatten(request.NegativePrompt ?? ""), null) : null;

        using Img2ImgResolver.Img2ImgSpec? img2img = initIsReference ? null : RecipeImg2ImgBinder.Resolve(request, width, height);
        TextToImageRequest inner = RecipeImg2ImgBinder.Apply(
            new TextToImageRequest
            {
                SigmaShift = RecipeRequestMapper.MapFluxMaxShift(request.SigmaShift),
                SeamlessTiling = request.SeamlessTiling,
                VariationSeed = request.VariationSeed?.Seed ?? -1,
                VariationSeedStrength = request.VariationSeed?.Strength ?? 0,
                Prompt = request.Prompt,
                NegativePrompt = request.NegativePrompt ?? "",
                Width = width,
                Height = height,
                Steps = steps,
                CfgScale = cfg,
                Seed = RecipeRequestMapper.MapSeed(request.Seed),
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
            },
            img2img);

        List<Tensor> referenceTensors = new List<Tensor>(references.Images.Count);
        try
        {
            foreach (ImageData reference in references.Images)
            {
                Logs.Debug($"[Flux3] reference {referenceTensors.Count}: {reference.Width}x{reference.Height}");
                referenceTensors.Add(FeatureImaging.RgbToTensorMinusOneOne(reference.Rgb, reference.Width, reference.Height));
            }
            Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel, totalSteps: steps);
            (byte[] rgb, int outW, int outH, int seed) = _pipeline.Generate(promptTokens, negativeTokens, inner, referenceTensors, bridge);
            if (crop is { } inset)
            {
                ImageData cut = FeatureImaging.CropRgb24(new ImageData { Rgb = rgb, Width = outW, Height = outH }, inset.X, inset.Y, inset.Width, inset.Height);
                (rgb, outW, outH) = (cut.Rgb, cut.Width, cut.Height);
            }
            return new ImageResult
            {
                Rgb = rgb,
                Width = outW,
                Height = outH,
                Seed = seed,
                Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                {
                    ["arch"] = "flux3",
                    ["variant"] = _variant.Variant.Id,
                    ["size"] = string.Create(CultureInfo.InvariantCulture, $"{outW}x{outH}"),
                    ["seed"] = seed.ToString(CultureInfo.InvariantCulture),
                    ["steps"] = steps.ToString(CultureInfo.InvariantCulture),
                    ["references"] = referenceTensors.Count.ToString(CultureInfo.InvariantCulture),
                },
            };
        }
        finally
        {
            foreach (Tensor tensor in referenceTensors) tensor.Dispose();
        }
    }

    /// <summary>The Qwen3-VL chat template (no think block, no system turn) around the prompt, the layout table appended
    /// as unweighted text, right-padded to a multiple of 80. The valid length ends at the first pad id, where ComfyUI's
    /// attention mask ends.</summary>
    private Flux3PromptTokens Tokenize(string prompt, string? layoutTable)
    {
        List<WeightedSpan> spans = [.. PromptWeighting.Parse(prompt)];
        if (layoutTable is not null)
            spans.Add(new WeightedSpan(string.Concat(" ", layoutTable), 1f));
        WeightedTokenSequence sequence;
        if (!PromptWeighting.HasWeights(spans))
        {
            int[] ids = _tokenizer.EncodeChatUnpadded(PromptWeighting.Join(spans), systemPrompt: null, includeThinkBlock: false);
            float[] ones = new float[ids.Length];
            Array.Fill(ones, 1f);
            sequence = new WeightedTokenSequence(ids, ones) { UniformWeight = 1f };
        }
        else
        {
            (int[] prefix, int[] suffix) = _tokenizer.ChatTemplateIds(includeThinkBlock: false);
            sequence = WeightedTokenBuilder.Build(spans, _tokenizer.EncodeRaw, prefix, suffix);
        }
        int valid = Array.IndexOf(sequence.Tokens, _tokenizer.PadTokenId);
        valid = valid < 0 ? sequence.Tokens.Length : valid;
        if (valid == 0)
            throw new InvalidOperationException("FLUX.3 prompt tokenized to nothing before the first pad token.");
        return new Flux3PromptTokens(sequence.PadToMultiple(_config.TextPadMultiple, _tokenizer.PadTokenId), valid);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        new CompositeDisposable([.. Enumerable.Reverse(_owned)]).Dispose();
    }
}
