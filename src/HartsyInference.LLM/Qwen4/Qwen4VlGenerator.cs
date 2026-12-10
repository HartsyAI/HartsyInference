using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Image chat on a <c>qwen4exp</c> GGUF trunk (<see cref="Qwen4SsmModel"/>) with its Qwen3-VL mmproj tower: the tower's merged rows fill
/// the placeholder run <see cref="Qwen4ConversationEncoder"/> renders, the prompt prefills once with its M-RoPE positions, and decode continues
/// on the carried state one token at a time.</summary>
public sealed class Qwen4VlGenerator
{
    private const string VisionStart = "<|vision_start|>", ImagePad = "<|image_pad|>", VisionEnd = "<|vision_end|>";

    private readonly Qwen4SsmModel _model;
    private readonly ILlmTokenizer _tok;
    private readonly IVlmImageEncoder _vision;
    private readonly int _patch, _merge;
    private readonly IBackend _visionBackend;
    private readonly Qwen4ChatEncoder.VisionLayout _layout;

    /// <param name="model">The loaded trunk.</param>
    /// <param name="tokenizer">The GGUF's tokenizer; it must hold the three image control tokens.</param>
    /// <param name="vision">The image tower; its merged rows must be the trunk's hidden width.</param>
    /// <param name="patchSize">The tower's patch size in pixels.</param>
    /// <param name="merge">The tower's spatial merge factor.</param>
    /// <param name="visionBackend">The backend the tower runs on.</param>
    /// <exception cref="NotSupportedException">The tokenizer lacks an image control token, or the GGUF names a different placeholder.</exception>
    public Qwen4VlGenerator(Qwen4SsmModel model, ILlmTokenizer tokenizer, IVlmImageEncoder vision, int patchSize, int merge, IBackend visionBackend)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(vision);
        ArgumentNullException.ThrowIfNull(visionBackend);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(patchSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(merge);
        _model = model;
        _tok = tokenizer;
        _vision = vision;
        _patch = patchSize;
        _merge = merge;
        _visionBackend = visionBackend;
        _layout = ResolveLayout(tokenizer, model.Metadata);
    }

    /// <summary>The image control ids from the tokenizer. The GGUF's <c>ple.image_token_id</c>, when present, must name the same placeholder.</summary>
    /// <exception cref="NotSupportedException">A control token is missing, or the placeholder disagrees with the GGUF.</exception>
    public static Qwen4ChatEncoder.VisionLayout ResolveLayout(ILlmTokenizer tokenizer, GgufMetadata? metadata)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        int start = Special(tokenizer, VisionStart), pad = Special(tokenizer, ImagePad), end = Special(tokenizer, VisionEnd);
        if (metadata is not null && metadata.TryGetValue("qwen4exp.ple.image_token_id", out object? declared) && declared is not null
            && Convert.ToInt64(declared) != pad)
        {
            throw new NotSupportedException($"The qwen4exp GGUF's ple.image_token_id is {declared}, but its tokenizer maps {ImagePad} to {pad}.");
        }
        return new Qwen4ChatEncoder.VisionLayout(start, pad, end);
    }

    /// <summary>Answers <paramref name="messages"/>, whose one <see cref="ImageBlock"/> (index 0) is <paramref name="pixelValues"/>.</summary>
    /// <param name="pixelValues">The preprocessed image, <c>[1, 3, H, W]</c>, a whole number of merged patches.</param>
    /// <param name="messages">The conversation; one user turn carries the image block.</param>
    /// <param name="thinking">Reasoning on (effort high) or off.</param>
    /// <param name="maxTokens">The most tokens to generate.</param>
    /// <param name="sampling">The sampler settings.</param>
    /// <param name="cancel">Checked before the prefill and between decode steps.</param>
    /// <exception cref="NotSupportedException">The tower's rows are not the trunk's hidden width.</exception>
    public VisionGeneration Generate(Tensor pixelValues, IReadOnlyList<ChatMessage> messages, bool thinking, int maxTokens, SamplingOptions sampling,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(pixelValues);
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(sampling);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        int hidden = _model.Trunk.Config.HiddenSize;

        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(_visionBackend, _vision, pixelValues, _patch, _merge);
        if (features.Hidden != hidden)
            throw new NotSupportedException($"The vision tower emits {features.Hidden}-wide rows; the Qwen4 trunk is {hidden} wide, so this mmproj is not its tower.");
        EncodeOptions options = new() { Thinking = thinking, AddGenerationPrompt = true, Images = [new ImageGrid(features.Grid.W, features.Grid.H)] };
        EncodedConversation prompt = new Qwen4ConversationEncoder(_layout).Encode(_tok, messages, options);
        if (prompt.ImageSpans.Count != 1)
            throw new ArgumentException($"The conversation renders {prompt.ImageSpans.Count} images; the Qwen4 image path takes one.", nameof(messages));
        int[] positions = MRopePositions.Build(prompt.Ids, _layout.ImagePad, [features.Grid], out _);
        Logs.Info($"[Qwen4VlGenerator] image grid {features.Grid.H}x{features.Grid.W} ({features.Tokens} tokens); prompt {prompt.Ids.Length} tokens; "
            + $"max new tokens {maxTokens}; reasoning open {prompt.InitialParserState.ReasoningOpen}.");

        cancel.ThrowIfCancellationRequested();
        SamplerChain sampler = SamplerChain.FromOptions(sampling, _tok, _model.VocabSize);
        HashSet<int> stops = StopIds();
        List<int> history = [];
        float[] logits = _model.PrefillWithImages(prompt.Ids, _layout.ImagePad, features.Rows, positions);
        int token = sampler.Next(logits, history);
        int? openId = _tok.SpecialId(SpecialLiteralEscaper.ReasoningMarkers[0]), closeId = _tok.SpecialId(SpecialLiteralEscaper.ReasoningMarkers[1]);
        StringBuilder text = new();
        for (int step = 0; step < maxTokens && !stops.Contains(token); step++)
        {
            cancel.ThrowIfCancellationRequested();
            text.Append(Qwen35VlGenerator.PieceText(_tok, token, openId, closeId));
            history.Add(token);
            if (step + 1 == maxTokens) break;
            logits = _model.ForwardLastLogits(_visionBackend, [token]);
            token = sampler.Next(logits, history);
        }
        return new VisionGeneration(text.ToString(), StoppedOnToken: stops.Contains(token));
    }

    /// <summary>The tokenizer's stop ids plus the turn end and end of text the Qwen4 chat protocol stops on.</summary>
    private HashSet<int> StopIds()
    {
        HashSet<int> stops = new(_tok.StopIds);
        foreach (string literal in (string[])["<|im_end|>", "<|endoftext|>"])
            if (_tok.SpecialId(literal) is { } id) stops.Add(id);
        return stops;
    }

    private static int Special(ILlmTokenizer tokenizer, string literal) => tokenizer.SpecialId(literal)
        ?? throw new NotSupportedException($"The qwen4exp tokenizer has no {literal} control token, so the image prompt cannot be framed.");
}
