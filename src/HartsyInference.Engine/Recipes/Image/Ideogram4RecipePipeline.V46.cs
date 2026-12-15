using System.Diagnostics;
using System.Globalization;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Prompting.Dialects;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Ideogram 4.6 dev: text-to-image, and edits from one or more reference images the prompt calls "image 1", "image 2" and so on.
/// The prompt is natural language or a JSON caption, passed on as written.</summary>
public sealed partial class Ideogram4RecipePipeline
{
    /// <summary>The template's closing <c>&lt;|im_start|&gt;assistant\n</c>, which 4.6 leaves out when there are references.</summary>
    private const int AssistantTurnTokens = 3;

    /// <summary>Opens the magic prompt of an adapter folder over this pipeline's text encoder file; null on Ideogram 4.</summary>
    internal Func<string, IIdeogram46MagicPrompt>? OpenMagicPrompt { get; init; }

    /// <summary>Refuses a magic prompt the GPU cannot run, before anything is evicted for it; null when there is nothing to refuse.</summary>
    internal Action? CheckMagicPrompt { get; init; }

    /// <summary>The transformer's file name, reported with every image: a model has several builds, and which one ran decides speed and memory.</summary>
    internal string CheckpointName { get; init; } = "";

    /// <inheritdoc/>
    /// <remarks>An edit defaults to the exact size of the image it edits.</remarks>
    public (int Width, int Height)? DefaultSize(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!_conditional.Config.SupportsReferences) return null;
        IReadOnlyList<ImageData> references = Ideogram46Request.References(request);
        return references.Count == 0 ? null : (references[0].Width, references[0].Height);
    }

    private ImageResult GenerateV46(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        IReadOnlyList<ImageData> images = Ideogram46Request.References(request);
        ImageData? edited = images.Count > 0 ? images[0] : null;
        (int width, int height) = Ideogram46Request.OutputSize(settings.Width, settings.Height, edited);
        if (width != settings.Width || height != settings.Height)
            Logs.Info($"[Ideogram4] Generating at {width}x{height} for the requested {settings.Width}x{settings.Height}.");
        foreach (string note in Ideogram46Request.Ignored(request)) Logs.Warning($"[Ideogram4] {note}");
        Ideogram46Request.RequireNoRegionsWithReferences(request.Prompt, images.Count);
        // One seed for the magic prompt and the image, so the seed an image reports makes both again.
        int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? SeedGenerator.RandomSeed();
        (string Text, int TokensIn, int TokensOut)? caption = ExpandPrompt(request, width, height, images, seed, cancel);
        if (caption is not null) request = request with { Prompt = caption.Value.Text };
        if (Ideogram46Captions.IsJson(request.Prompt))
        {
            foreach (string issue in Ideogram46Captions.Verify(request.Prompt)) Logs.Warning($"[Ideogram4] JSON caption: {issue}");
        }
        Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.V46Turbo12 with { NumSteps = settings.Steps };

        (WeightedTokenSequence prompt, RegionalPlan? regions) = EncodePrompt(request.Prompt, width, height, preset.NumSteps);
        if (edited is not null) prompt = WithoutAssistantTurn(prompt);
        Tensor[] references = [];
        byte[] rgb;
        int usedSeed;
        try
        {
            references = Ideogram46Request.ToVaeInputs(images);
            TextToImageRequest inner = new()
            {
                SeamlessTiling = request.SeamlessTiling,
                VariationSeed = request.VariationSeed?.Seed ?? -1,
                VariationSeedStrength = request.VariationSeed?.Strength ?? 0,
                Prompt = request.Prompt,
                NegativePrompt = "",
                Width = width,
                Height = height,
                Steps = preset.NumSteps,
                CfgScale = 1.0f,
                Seed = seed,
                Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
            };
            (rgb, width, height, usedSeed) = _pipeline.GenerateFromTokens(prompt.Tokens, inner, preset,
                RecipeProgressAdapter.Create(progress, cancel), regions, prompt, references);
        }
        finally
        {
            foreach (Tensor reference in references) reference.Dispose();
            RegionalPromptResolver.DisposeRegions(regions);
        }

        ImageData output = new() { Rgb = rgb, Width = width, Height = height };
        bool snapback = false;
        if (edited is not null && settings.Width == edited.Width && settings.Height == edited.Height)
        {
            if (width != edited.Width || height != edited.Height)
            {
                output = new ImageData
                {
                    Rgb = FeatureImaging.ResizeRgb24BicubicPil(output, edited.Width, edited.Height), Width = edited.Width, Height = edited.Height,
                };
            }
            snapback = RequestExtras.Bool(request.Extra, RequestExtras.EditSnapback, true);
            // As the reference: the first reference image is the one restored, also when the request calls it a reference and not an init image.
            if (snapback)
            {
                Stopwatch watch = Stopwatch.StartNew();
                output = EditSnapback.Apply(output, edited);
                Logs.Info($"[Ideogram4] Snapback in {watch.ElapsedMilliseconds}ms");
            }
        }
        (double Text, double Upload, double Denoise, double Decode) time = _pipeline.LastTimings;
        Dictionary<string, string> meta = new(StringComparer.OrdinalIgnoreCase)
        {
            ["arch"] = "ideogram4",
            ["variant"] = Ideogram4Variants.V46.Id,
            ["size"] = $"{output.Width}x{output.Height}",
            ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
            ["steps"] = preset.NumSteps.ToString(CultureInfo.InvariantCulture),
            ["preset"] = preset.Name,
            ["references"] = images.Count.ToString(CultureInfo.InvariantCulture),
            ["snapback"] = snapback ? "on" : "off",
            ["transformer"] = CheckpointName,
            ["weights"] = _pipeline.LastDenoiseStreamed ? "streamed" : "resident",
            ["seconds"] = string.Create(CultureInfo.InvariantCulture, $"text {time.Text / 1000:F1}, upload {time.Upload / 1000:F1}, denoise {time.Denoise / 1000:F1}, decode {time.Decode / 1000:F1}"),
        };
        if (caption is not null)
        {
            meta["magic_prompt"] = caption.Value.Text;
            meta["magic_prompt_tokens"] = $"{caption.Value.TokensIn} in, {caption.Value.TokensOut} out";
        }
        return new ImageResult
        {
            Rgb = output.Rgb,
            Width = output.Width,
            Height = output.Height,
            Seed = usedSeed,
            Meta = meta,
        };
    }

    /// <summary>The caption the magic prompt writes for the request, or null when the request names no adapter or is a caption already. The
    /// language model and the transformer do not share the device, so the transformer is taken off first.</summary>
    private (string Text, int TokensIn, int TokensOut)? ExpandPrompt(ImageRequest request, int width, int height, IReadOnlyList<ImageData> references, int seed, CancellationToken cancel)
    {
        string? folder = RequestExtras.String(request.Extra, RequestExtras.MagicPromptAdapter);
        if (string.IsNullOrWhiteSpace(folder) || Ideogram46Captions.IsJson(request.Prompt)) return null;
        if (RegionalPromptResolver.HasRegionParts(request.Prompt))
            throw new NotSupportedException("The magic prompt rewrites the whole prompt, so it cannot be combined with region tags.");
        if (OpenMagicPrompt is null) throw new InvalidOperationException("This pipeline was built without a magic prompt.");
        CheckMagicPrompt?.Invoke();
        _pipeline.EvictResidentWeights();
        using IIdeogram46MagicPrompt magicPrompt = OpenMagicPrompt(folder);
        string caption = magicPrompt.Expand(request.Prompt, width, height, references, (ulong)seed, cancel);
        Logs.Info($"[Ideogram4] Magic prompt caption: {caption}");
        return (caption, magicPrompt.TokensIn, magicPrompt.TokensOut);
    }

    /// <summary>Drops the template's assistant turn. The encoder is causal, so the remaining features are those of the shorter prompt.</summary>
    private WeightedTokenSequence WithoutAssistantTurn(WeightedTokenSequence prompt)
    {
        (_, int[] suffix) = _tokenizer.ChatTemplateIds(includeThinkBlock: false);
        ReadOnlySpan<int> turn = suffix.AsSpan(suffix.Length - AssistantTurnTokens);
        if (!prompt.Tokens.AsSpan().EndsWith(turn))
            throw new ArgumentException($"The prompt is longer than the {_tokenizer.MaxLength} tokens Ideogram 4.6 reads; shorten it.");
        return prompt.Truncate(prompt.Tokens.Length - AssistantTurnTokens);
    }
}
