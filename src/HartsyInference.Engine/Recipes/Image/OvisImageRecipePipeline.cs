using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A constructed Ovis-Image pipeline driven against the native <see cref="ImageRequest"/>. It owns the Qwen3-1.7B encoder and tokenizer: it turns the prompt (and, for CFG, the negative prompt) into 256 text rows through <see cref="OvisImageTextConditioning"/>, evicts the encoder, then hands the rows to <see cref="OvisImagePipeline.GenerateFromEmbeddings"/>. The last prompt's rows are kept, so a seed-only change skips the encoder.</summary>
public sealed class OvisImageRecipePipeline(OvisImagePipeline pipeline, LlamaStyleEncoder encoder, Qwen3Tokenizer tokenizer,
    IBackend textBackend, IDisposable checkpoint, IReadOnlyList<IDisposable> loaders) : IRecipePipeline
{
    private string? _cachedPrompt, _cachedNegative;
    private Tensor? _cachedCond, _cachedUncond;

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string prompt = request.Prompt;
        string negative = request.NegativePrompt ?? "";
        float cfg = settings.CfgScale;
        bool useCfg = cfg > 1.0f;

        Tensor cond = Rows(ref _cachedPrompt, ref _cachedCond, prompt);
        Tensor? uncond = useCfg ? Rows(ref _cachedNegative, ref _cachedUncond, negative) : null;

        // Ovis-Image's VAE factor is 8 and the DiT packs 2x2, so sizes are multiples of 16.
        int width = Math.Max(16, settings.Width / 16 * 16);
        int height = Math.Max(16, settings.Height / 16 * 16);
        TextToImageRequest inner = new()
        {
            SigmaShift = RecipeRequestMapper.MapSigmaShift(request.SigmaShift),
            SeamlessTiling = request.SeamlessTiling,
            VariationSeed = request.VariationSeed?.Seed ?? -1,
            VariationSeedStrength = request.VariationSeed?.Strength ?? 0,
            Prompt = prompt,
            NegativePrompt = negative,
            Width = width,
            Height = height,
            Steps = settings.Steps,
            CfgScale = cfg,
            Seed = RecipeRequestMapper.MapSeed(request.Seed),
            Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
        };
        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel);
        (byte[] rgb, int outWidth, int outHeight, int usedSeed) = pipeline.GenerateFromEmbeddings(cond, uncond, inner, bridge);

        return new ImageResult
        {
            Rgb = rgb,
            Width = outWidth,
            Height = outHeight,
            Seed = usedSeed,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "ovis-image",
                ["size"] = $"{outWidth}x{outHeight}",
                ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = settings.Steps.ToString(CultureInfo.InvariantCulture),
                ["cfg"] = cfg.ToString(CultureInfo.InvariantCulture),
            },
        };
    }

    /// <summary>The text rows of <paramref name="text"/>: the cached ones when it is the last text encoded in this slot, otherwise a fresh encode with the encoder resident only for its duration (the DiT needs the card next).</summary>
    private Tensor Rows(ref string? cachedText, ref Tensor? cachedRows, string text)
    {
        if (cachedRows is not null && string.Equals(cachedText, text, StringComparison.Ordinal))
            return cachedRows;

        textBackend.PreloadWeights(encoder.EnumerateWeights());
        Tensor rows;
        try
        {
            rows = OvisImageTextConditioning.Encode(textBackend, encoder, tokenizer, text);
        }
        finally
        {
            textBackend.FreeWeights(encoder.EnumerateWeights());
            textBackend.Sync();
        }
        cachedRows?.Dispose();
        cachedRows = rows;
        cachedText = text;
        return rows;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        pipeline.Dispose();
        encoder.Dispose();
        tokenizer.Dispose();
        _cachedCond?.Dispose();
        _cachedUncond?.Dispose();
        checkpoint.Dispose();
        foreach (IDisposable loader in loaders) loader.Dispose();
    }
}
