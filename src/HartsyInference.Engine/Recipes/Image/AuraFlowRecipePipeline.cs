using System.Globalization;
using HartsyInference.Core.Runtime;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Tokenizers;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Runs AuraFlow and owns the pipeline, tokenizer, checkpoint resources and merged LoRA stack.</summary>
/// <remarks>The checkpoint owner includes Pile-T5-XL because the diffusion pipeline borrows it.</remarks>
public sealed class AuraFlowRecipePipeline(AuraFlowPipeline pipeline, T5Tokenizer tokenizer, IDisposable checkpoint,
    MergedLoraStack? loraStack = null) : IRecipePipeline
{
    private readonly AuraFlowPipeline _pipeline = pipeline;
    private readonly T5Tokenizer _tokenizer = tokenizer;
    private readonly CompositeDisposable _owned = new(pipeline, tokenizer, checkpoint, loraStack);

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string prompt = request.Prompt;
        string negative = request.NegativePrompt ?? "";

        // Declaring ComfyBlend is what stops ImagesService collapsing `(word:N)`, so the recipe owns the grammar
        // now. Pile-T5 pads to a fixed 256, so the empty baseline the blend subtracts is prompt-independent and
        // the pipeline encodes it once.
        (int[] promptTokens, float[]? promptWeights) = T5WeightedConditioning.Tokenize(_tokenizer, prompt);
        (int[] negTokens, float[]? negativeWeights) = T5WeightedConditioning.Tokenize(_tokenizer, negative);
        int[] promptMask = _tokenizer.AttentionMask(promptTokens);
        int[] negMask = _tokenizer.AttentionMask(negTokens);

        int[] emptyTokens = T5WeightedConditioning.EmptyTokens(_tokenizer);

        (int reqWidth, int reqHeight) = (settings.Width, settings.Height);
        using Img2ImgResolver.Img2ImgSpec? img2img = RecipeImg2ImgBinder.Resolve(request, reqWidth, reqHeight);
        TextToImageRequest inner = RecipeImg2ImgBinder.Apply(RecipeRequestMapper.ToTextToImage(request, settings, negative), img2img);

        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel);

        (byte[] rgb, int width, int height, int usedSeed) = _pipeline.GenerateFromTokens(
            promptTokens, negTokens, promptMask, negMask, inner, bridge,
            promptWeights, negativeWeights, emptyTokens, _tokenizer.AttentionMask(emptyTokens));

        return new ImageResult
        {
            Rgb = rgb,
            Width = width,
            Height = height,
            Seed = usedSeed,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "auraflow",
                ["size"] = $"{width}x{height}",
                ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = (settings.Steps).ToString(CultureInfo.InvariantCulture),
            },
        };
    }

    /// <inheritdoc/>
    public void Dispose() => _owned.Dispose();
}
