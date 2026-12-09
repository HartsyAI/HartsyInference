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

        EncodeMissing(prompt, useCfg ? negative : null);
        Tensor cond = _cachedCond!;
        Tensor? uncond = useCfg ? _cachedUncond : null;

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

    /// <summary>Makes the cached rows current for the prompt and, when guidance needs it, the negative. The encoder is placed on the device once for whatever is missing and evicted after both encodes (the DiT needs the card next); a text already cached costs nothing.</summary>
    private void EncodeMissing(string prompt, string? negative)
    {
        bool needPrompt = _cachedCond is null || !string.Equals(_cachedPrompt, prompt, StringComparison.Ordinal);
        bool needNegative = negative is not null && (_cachedUncond is null || !string.Equals(_cachedNegative, negative, StringComparison.Ordinal));
        if (!needPrompt && !needNegative)
            return;

        Tensor? newCond = null, newUncond = null;
        textBackend.PreloadWeights(encoder.EnumerateWeights());
        try
        {
            if (needPrompt) newCond = OvisImageTextConditioning.Encode(textBackend, encoder, tokenizer, prompt);
            if (needNegative) newUncond = OvisImageTextConditioning.Encode(textBackend, encoder, tokenizer, negative!);
        }
        catch
        {
            newCond?.Dispose();
            newUncond?.Dispose();
            throw;
        }
        finally
        {
            textBackend.FreeWeights(encoder.EnumerateWeights());
            textBackend.Sync();
        }
        if (newCond is not null)
        {
            _cachedCond?.Dispose();
            _cachedCond = newCond;
            _cachedPrompt = prompt;
        }
        if (newUncond is not null)
        {
            _cachedUncond?.Dispose();
            _cachedUncond = newUncond;
            _cachedNegative = negative;
        }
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
