using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Image chat on a <c>qwen4exp</c> GGUF trunk (<see cref="Qwen4SsmModel"/>) from its Qwen3-VL mmproj tower's rows: the merged rows fill
/// the placeholder run <see cref="Qwen4ConversationEncoder"/> renders, the prompt prefills once with its M-RoPE positions, and decode continues
/// on the carried state one token at a time. The caller encodes the image, so it decides where the tower runs and when it is freed.</summary>
public sealed class Qwen4VlGenerator
{
    private const string VisionStart = "<|vision_start|>", ImagePad = "<|image_pad|>", VisionEnd = "<|vision_end|>";

    private readonly Qwen4SsmModel _model;
    private readonly ILlmTokenizer _tok;
    private readonly IBackend _backend;
    private readonly Qwen4ChatEncoder.VisionLayout _layout;

    /// <param name="model">The loaded trunk.</param>
    /// <param name="tokenizer">The GGUF's tokenizer; it must hold the three image control tokens.</param>
    /// <param name="backend">The trunk's output backend, which the decode steps name.</param>
    /// <exception cref="NotSupportedException">The tokenizer lacks an image control token, or the GGUF names a different placeholder.</exception>
    public Qwen4VlGenerator(Qwen4SsmModel model, ILlmTokenizer tokenizer, IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(backend);
        _model = model;
        _tok = tokenizer;
        _backend = backend;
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

    /// <summary>Answers <paramref name="messages"/>, whose one <see cref="ImageBlock"/> (index 0) is the image <paramref name="features"/> encode.</summary>
    /// <param name="features">The tower's merged rows and grid for the image.</param>
    /// <param name="messages">The conversation; one user turn carries the image block.</param>
    /// <param name="enableThinking">The request's thinking switch; null is off. An explicit false also drops <paramref name="reasoningEffort"/>.</param>
    /// <param name="reasoningEffort">The request's effort (low, high or max), which alone turns thinking on; a numeric one is refused by name.</param>
    /// <param name="maxTokens">The most tokens to generate.</param>
    /// <param name="sampling">The sampler settings.</param>
    /// <param name="reasoningOpen">Whether the rendered prompt leaves a reasoning block open, so the output starts inside it.</param>
    /// <param name="cancel">Checked before the prefill and between decode steps.</param>
    /// <exception cref="NotSupportedException">The tower's rows are not the trunk's hidden width.</exception>
    public VisionGeneration Generate(Qwen4ImageFeatures features, IReadOnlyList<ChatMessage> messages, bool? enableThinking, int? reasoningEffort, int maxTokens,
        SamplingOptions sampling, out bool reasoningOpen, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(features);
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(sampling);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        int hidden = _model.Trunk.Config.HiddenSize;
        if (features.Hidden != hidden)
            throw new NotSupportedException($"The vision tower emits {features.Hidden}-wide rows; the Qwen4 trunk is {hidden} wide, so this mmproj is not its tower.");
        EncodeOptions options = ChatTemplateEncoderAdapter.Options(addGenerationPrompt: true, enableThinking, tools: null, reasoningEffort)
            with { Images = [new ImageGrid(features.Grid.W, features.Grid.H)] };
        EncodedConversation prompt = new Qwen4ConversationEncoder(_layout).Encode(_tok, messages, options);
        if (prompt.ImageSpans.Count != 1)
            throw new ArgumentException($"The conversation renders {prompt.ImageSpans.Count} images; the Qwen4 image path takes one.", nameof(messages));
        int[] positions = MRopePositions.Build(prompt.Ids, _layout.ImagePad, [features.Grid], out _);
        reasoningOpen = prompt.InitialParserState.ReasoningOpen;
        Logs.Info($"[Qwen4VlGenerator] image grid {features.Grid.H}x{features.Grid.W} ({features.Tokens} tokens); prompt {prompt.Ids.Length} tokens; "
            + $"max new tokens {maxTokens}; reasoning open {prompt.InitialParserState.ReasoningOpen}.");

        cancel.ThrowIfCancellationRequested();
        SamplerChain sampler = SamplerChain.FromOptions(sampling, _tok, _model.VocabSize);
        HashSet<int> stops = StopIds();
        List<int> history = [];
        float[] logits = _model.PrefillWithImages(prompt.Ids, _layout.ImagePad, features.Rows, positions, maxTokens);
        int token = sampler.Next(logits, history);
        int? openId = _tok.SpecialId(SpecialLiteralEscaper.ReasoningMarkers[0]), closeId = _tok.SpecialId(SpecialLiteralEscaper.ReasoningMarkers[1]);
        StringBuilder text = new();
        for (int step = 0; step < maxTokens && !stops.Contains(token); step++)
        {
            cancel.ThrowIfCancellationRequested();
            text.Append(Qwen35VlGenerator.PieceText(_tok, token, openId, closeId));
            history.Add(token);
            if (step + 1 == maxTokens) break;
            logits = _model.ForwardLastLogits(_backend, [token]);
            token = sampler.Next(logits, history);
        }
        return new VisionGeneration(text.ToString(), StoppedOnToken: stops.Contains(token)) { PromptTokens = prompt.Ids.Length, Tokens = history.Count };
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
