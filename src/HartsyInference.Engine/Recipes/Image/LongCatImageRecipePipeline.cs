using System.Globalization;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A constructed LongCat-Image pipeline driven against the native <see cref="ImageRequest"/>. Builds the templated token
/// ids (<see cref="LongCatImagePrompt"/>) and calls <see cref="LongCatImagePipeline.GenerateFromTokens"/>; it owns every
/// <paramref name="components"/> entry, released in reverse order.</summary>
public sealed class LongCatImageRecipePipeline(LongCatImagePipeline pipeline, Qwen3Tokenizer tokenizer, Qwen25VlMultimodalEncoder? multimodal,
    ResolvedModelVariant variant, List<IDisposable> components)
    : IRecipePipeline
{
    private int _disposed;

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        int steps = settings.Steps;
        float cfg = settings.CfgScale;
        cfg = EffectiveCfg(variant, cfg);
        // An edit builds its prompts around the reference's vision tokens and takes its size from the reference; refuse a missing one by name
        // rather than run the edit build as text-to-image.
        LongCatEditInput? edit = null;
        LongCatImagePromptTokens positive, negative = null!;
        bool useCfg = cfg > 1f;
        try
        {
            string prompt = PromptTagFlattening.Flatten(request.Prompt);
            string negativePrompt = PromptTagFlattening.Flatten(request.NegativePrompt ?? "");
            if (LongCatImageVariants.IsEdit(variant))
            {
                ImageData source = request.Img2Img?.InitImage ?? throw new InvalidOperationException(
                    $"{variant.Variant.DisplayName} edits an image: supply the init image (Img2Img.InitImage) the instruction applies to.");
                if (multimodal is null)
                {
                    throw new InvalidOperationException($"{variant.Variant.DisplayName} was constructed without the vision tower.");
                }
                edit = LongCatImageEditReference.Resolve(source);
                int visionTokens = multimodal.CountImageTokens(edit.VisionImage);
                positive = LongCatImagePrompt.BuildEdit(tokenizer, prompt, visionTokens);
                if (useCfg)
                {
                    negative = LongCatImagePrompt.BuildEdit(tokenizer, negativePrompt, visionTokens);
                }
            }
            else
            {
                positive = LongCatImagePrompt.Build(tokenizer, prompt);
                if (useCfg)
                {
                    negative = LongCatImagePrompt.Build(tokenizer, negativePrompt);
                }
            }

            TextToImageRequest inner = new()
            {
                SigmaShift = RecipeRequestMapper.MapSigmaShift(request.SigmaShift),
                SeamlessTiling = request.SeamlessTiling,
                VariationSeed = request.VariationSeed?.Seed ?? -1,
                VariationSeedStrength = request.VariationSeed?.Strength ?? 0,
                Prompt = prompt,
                NegativePrompt = request.NegativePrompt ?? "",
                Width = edit?.Width ?? settings.Width,
                Height = edit?.Height ?? settings.Height,
                Steps = steps,
                CfgScale = cfg,
                Seed = RecipeRequestMapper.MapSeed(request.Seed),
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
            };
            Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel, totalSteps: steps);
            (byte[] rgb, int width, int height, int seed) = pipeline.GenerateFromTokens(positive, useCfg ? negative : null, inner, bridge, edit);
            return new ImageResult
            {
                Rgb = rgb,
                Width = width,
                Height = height,
                Seed = seed,
                Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                {
                    ["arch"] = "longcat-image",
                    ["variant"] = variant.Id,
                    ["size"] = $"{width}x{height}",
                    ["seed"] = seed.ToString(CultureInfo.InvariantCulture),
                    ["steps"] = steps.ToString(CultureInfo.InvariantCulture),
                    ["cfg"] = cfg.ToString(CultureInfo.InvariantCulture),
                },
            };
        }
        finally
        {
            edit?.ReferencePixels.Dispose();
            edit?.VisionImage.Dispose();
        }
    }

    /// <summary>The CFG scale a build samples with. The distilled Edit-Turbo was trained without CFG and takes no negative prompt, so a higher
    /// request is run as 1 with a warning: guiding against an empty negative would be a different, unvalidated model.</summary>
    internal static float EffectiveCfg(ResolvedModelVariant variant, float requested)
    {
        if (!LongCatImageVariants.IsTurbo(variant) || requested <= 1f)
        {
            return requested;
        }
        Logs.Warning($"[LongCatImageRecipe] {variant.Variant.DisplayName} samples without CFG; the requested CFG scale {requested} is run as 1.");
        return 1f;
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
