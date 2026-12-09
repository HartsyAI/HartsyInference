using System.Globalization;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A constructed LongCat-Image pipeline driven against the native <see cref="ImageRequest"/>. Builds the templated token
/// ids (<see cref="LongCatImagePrompt"/>) and calls <see cref="LongCatImagePipeline.GenerateFromTokens"/>; it owns every
/// <paramref name="components"/> entry, released in reverse order.</summary>
public sealed class LongCatImageRecipePipeline(LongCatImagePipeline pipeline, Qwen3Tokenizer tokenizer, List<IDisposable> components)
    : IRecipePipeline
{
    private int _disposed;

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        int steps = settings.Steps;
        float cfg = settings.CfgScale;
        // The tokenizer reads the prompt as written: this family declares no emphasis grammar and no prompt scheduling, so
        // scheduling tags are collapsed to their first branch rather than reaching the encoder as literal text.
        string prompt = PromptTagFlattening.Flatten(request.Prompt);
        LongCatImagePromptTokens positive = LongCatImagePrompt.Build(tokenizer, prompt);
        LongCatImagePromptTokens? negative = cfg > 1f
            ? LongCatImagePrompt.Build(tokenizer, PromptTagFlattening.Flatten(request.NegativePrompt ?? ""))
            : null;

        TextToImageRequest inner = new()
        {
            SigmaShift = RecipeRequestMapper.MapSigmaShift(request.SigmaShift),
            SeamlessTiling = request.SeamlessTiling,
            VariationSeed = request.VariationSeed?.Seed ?? -1,
            VariationSeedStrength = request.VariationSeed?.Strength ?? 0,
            Prompt = prompt,
            NegativePrompt = request.NegativePrompt ?? "",
            Width = settings.Width,
            Height = settings.Height,
            Steps = steps,
            CfgScale = cfg,
            Seed = RecipeRequestMapper.MapSeed(request.Seed),
            Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
        };
        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel, totalSteps: steps);
        (byte[] rgb, int width, int height, int seed) = pipeline.GenerateFromTokens(positive, negative, inner, bridge);
        return new ImageResult
        {
            Rgb = rgb,
            Width = width,
            Height = height,
            Seed = seed,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "longcat-image",
                ["size"] = $"{width}x{height}",
                ["seed"] = seed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = steps.ToString(CultureInfo.InvariantCulture),
                ["cfg"] = cfg.ToString(CultureInfo.InvariantCulture),
            },
        };
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        for (int i = components.Count - 1; i >= 0; i--)
        {
            components[i].Dispose();
        }
    }
}
