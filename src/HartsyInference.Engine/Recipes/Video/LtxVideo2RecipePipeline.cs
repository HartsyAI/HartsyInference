using HartsyInference.Engine.Features;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>A constructed LTX-2.3 pipeline driven against the native <see cref="VideoRequest"/>. Tokenizes the prompt pair with the Gemma SentencePiece tokenizer — the pipeline runs the text tower and the per-modality connectors itself — and calls <see cref="LtxVideo2Pipeline.GenerateFromTokens"/>. Mirrors the SwarmUI backend's <c>LtxVideo2Loader.Generate</c>.</summary>
public sealed class LtxVideo2RecipePipeline : IVideoRecipePipeline
{
    private readonly LtxVideo2Pipeline _pipeline;
    private readonly LtxVideo2Config _config;
    private readonly ILtx2PromptTokenizer _tokenizer;
    private readonly ILtx2TextTower _gemma;
    private readonly LtxVideo2Transformer _transformer;
    private readonly LtxVideo2TextConnectors _connectors;
    private readonly LtxAudioVocoder? _vocoder;
    private readonly List<IDisposable> _loaders;
    private readonly MergedLoraStack? _loraStack;

    /// <summary>Wraps the constructed LTX-2 pipeline plus its text tower, taking ownership of every disposable.</summary>
    public LtxVideo2RecipePipeline(LtxVideo2Pipeline pipeline, LtxVideo2Config config, ILtx2PromptTokenizer tokenizer, ILtx2TextTower gemma,
        LtxVideo2Transformer transformer, LtxVideo2TextConnectors connectors, LtxAudioVocoder? vocoder, List<IDisposable> loaders, MergedLoraStack? loraStack = null)
    {
        _loraStack = loraStack;
        _pipeline = pipeline;
        _config = config;
        _tokenizer = tokenizer;
        _gemma = gemma;
        _transformer = transformer;
        _connectors = connectors;
        _vocoder = vocoder;
        _loaders = loaders;
    }

    /// <inheritdoc/>
    public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings,
        IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string prompt = request.Prompt;
        string negative = ResolveNegativePrompt(request);
        int steps = settings.Steps;
        (int width, int height) = VideoRecipeUtils.ResolveResolution(settings, _config.VaeSpatialCompression);
        int numFrames = settings.Frames;
        int frameRate = settings.Fps;
        float cfgScale = settings.CfgScale;

        // Conditioning length is family-specific (Gemma 3 pads to 256, Gemma 4 to 1024) and is part of the
        // conditioning, not padding — the connector replaces learnable registers positionally.
        (int[] promptTokens, float[]? promptWeights) = EncodeWeighted(_tokenizer, prompt);
        (int[] negTokens, float[]? negWeights) = EncodeWeighted(_tokenizer, negative);

        TextToImageRequest inner = new TextToImageRequest
        {
            Prompt = prompt,
            NegativePrompt = negative,
            Width = width,
            Height = height,
            Steps = steps,
            CfgScale = cfgScale,
            Seed = RecipeRequestMapper.MapSeed(request.Seed),
            // Routed through the resolver rather than read raw, so an unavailable sampler is refused by name here —
            // before the checkpoint loads — instead of deep inside the pipeline, or silently dropped.
            Scheduler = SamplingParamResolver.ResolveSchedulerName(request),
        };

        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel);

        try
        {
            LtxVideo2Pipeline.Ltx2Result result = _pipeline.GenerateFromTokens(promptTokens, negTokens, inner,
                numFrames, frameRate, bridge, promptWeights, negWeights);
            AudioBuffer audio = AudioBuffer.FromChannels(result.Audio, result.AudioSampleRate);
            Logs.Info($"[LtxVideo2RecipePipeline] Pipeline returned {result.Frames.Length} frames {result.Width}x{result.Height}"
                + (audio.IsEmpty ? "." : $" plus a {audio.SampleRate} Hz {audio.ChannelCount}ch soundtrack."));
            return VideoRecipeUtils.ToResult(result.Frames, result.Width, result.Height, request, audio.IsEmpty ? null : audio);
        }
        catch (Exception ex)
        {
            Logs.Error("[LtxVideo2RecipePipeline] Generation failed.", ex);
            throw;
        }
    }

    /// <summary>The conditioning ids plus one weight per id, or a null weight array when nothing is weighted.</summary>
    /// <remarks>An unweighted prompt keeps <see cref="ILtx2PromptTokenizer.EncodeForConditioning"/> verbatim, so
    /// wiring weighting moves no existing generation; only a prompt that actually carries emphasis is reassembled
    /// per span. The single sequence-start id is taken from the tokenizer rather than assumed, because the two
    /// implementations differ in whether their own encode already supplies one.</remarks>
    internal static (int[] Tokens, float[]? Weights) EncodeWeighted(ILtx2PromptTokenizer tokenizer, string text)
    {
        IReadOnlyList<WeightedSpan> spans = PromptWeighting.Parse(PromptTagFlattening.Flatten(text));
        if (!PromptWeighting.HasWeights(spans))
        {
            return (tokenizer.EncodeForConditioning(PromptWeighting.Join(spans)), null);
        }
        List<int> ids = new List<int>(64) { tokenizer.ConditioningStartId };
        List<float> weights = new List<float>(64) { 1f };
        foreach (WeightedSpan span in spans)
        {
            if (span.Text.Length == 0)
            {
                continue;
            }
            foreach (int id in tokenizer.EncodeSpan(span.Text))
            {
                ids.Add(id);
                weights.Add(span.Weight);
            }
        }
        return ([.. ids], [.. weights]);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _pipeline.Dispose();
        (_tokenizer as IDisposable)?.Dispose();   // Gemma 4's tokenizer holds no native handle
        _gemma.Dispose();
        _transformer.Dispose();
        _connectors.Dispose();
        (_vocoder as IDisposable)?.Dispose();
        // IDisposable, not SafeTensorsLoader: the list holds a CheckpointSource since the container flip, and an
        // element-typed foreach casts — it threw on every teardown, after the output was already written.
        foreach (IDisposable loader in _loaders)
        {
            loader.Dispose();
        }
        // Last: the stack owns the merged weight tensors the transformer was serving.
        _loraStack?.Dispose();
    }

    /// <summary>The negative prompt this recipe encodes: the request's own, or upstream's default
    /// (<see cref="LtxVideo2Recipe.DefaultNegativePrompt"/>) when it is null or blank.</summary>
    /// <param name="request">The video request.</param>
    internal static string ResolveNegativePrompt(VideoRequest request) =>
        RecipeNegativePrompt.OrDefault(request.NegativePrompt, LtxVideo2Recipe.DefaultNegativePrompt);
}
