using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.OutputParsing;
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
    /// <param name="tools">The tools the model may call, rendered into the prompt by the same encoder as text; the reply's calls come out
    /// of its parser as events.</param>
    /// <param name="onEvent">Receives each reasoning and content delta as its token is decoded, from the reply parser the text route
    /// uses. The result holds the same texts whole.</param>
    /// <param name="halted">Polled after each token's events; true ends the reply there, as a stop token would (a stop string matched in
    /// the content).</param>
    /// <param name="cancel">Checked before the prefill and between decode steps.</param>
    /// <exception cref="NotSupportedException">The tower's rows are not the trunk's hidden width.</exception>
    public VisionGeneration Generate(Qwen4ImageFeatures features, IReadOnlyList<ChatMessage> messages, bool? enableThinking, int? reasoningEffort, int maxTokens,
        SamplingOptions sampling, out bool reasoningOpen, IReadOnlyList<ToolSpec>? tools = null, Action<ParsedEvent>? onEvent = null,
            Func<bool>? halted = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(features);
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(sampling);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        int hidden = _model.Trunk.Config.HiddenSize;
        if (features.Hidden != hidden)
            throw new NotSupportedException($"The vision tower emits {features.Hidden}-wide rows; the Qwen4 trunk is {hidden} wide, so this mmproj is not its tower.");
        EncodeOptions options = ChatTemplateEncoderAdapter.Options(addGenerationPrompt: true, enableThinking, tools, reasoningEffort)
            with { Images = [new ImageGrid(features.Grid.W, features.Grid.H)] };
        Qwen4ConversationEncoder encoder = new(_layout);
        EncodedConversation prompt = encoder.Encode(_tok, messages, options);
        if (prompt.ImageSpans.Count != 1)
            throw new ArgumentException($"The conversation renders {prompt.ImageSpans.Count} images; the Qwen4 image path takes one.", nameof(messages));
        int[] positions = MRopePositions.Build(prompt.Ids, _layout.ImagePad, [features.Grid], out _);
        int fitted = ReplyBudget.Fit(maxTokens, prompt.Ids.Length, _model.ContextWindow, _model.DeclaredContext);
        if (fitted < maxTokens)
            Logs.Info($"[Qwen4VlGenerator] max_tokens {maxTokens:N0} cut to {fitted:N0}: the {prompt.Ids.Length:N0}-token prompt and the reply "
                + $"must fit {ReplyBudget.Describe(_model.ContextWindow, _model.DeclaredContext)}.");
        maxTokens = fitted;
        reasoningOpen = prompt.InitialParserState.ReasoningOpen;
        Logs.Info($"[Qwen4VlGenerator] image grid {features.Grid.H}x{features.Grid.W} ({features.Tokens} tokens); prompt {prompt.Ids.Length} tokens; "
            + $"max new tokens {maxTokens}; reasoning open {prompt.InitialParserState.ReasoningOpen}.");

        cancel.ThrowIfCancellationRequested();
        SamplerChain sampler = SamplerChain.FromOptions(sampling, _tok, _model.VocabSize);
        // The prefill's time runs from here, with the prompt already built and tokenized; the caller adds the tower's time (TextService.RunVision).
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        float[] logits = _model.PrefillWithImages(prompt.Ids, _layout.ImagePad, features.Rows, positions, maxTokens, cancel);
        IOutputParser parser = encoder.CreateParser(_tok, prompt.InitialParserState.ToParserState(), tools is { Count: > 0 } ? tools : null);
        return DecodeReply(logits, token => _model.ForwardLastLogits(_backend, [token]), sampler, StopIds(), maxTokens, parser, onEvent,
            prompt.Ids.Length, cancel, halted, started);
    }

    /// <summary>The decode loop of an image reply. Each generated token goes through <paramref name="parser"/>, so its reasoning and
    /// content deltas reach
    /// <paramref name="onEvent"/> as they are decoded and the result holds the parser's whole reasoning and content: what a stream sent,
    /// joined, is the result.</summary>
    /// <param name="firstLogits">The prefill's last-row logits.</param>
    /// <param name="step">Feeds one token back and returns the next row of logits.</param>
    /// <param name="promptTokens">The rows the prefill consumed, for the result.</param>
    /// <param name="started">The <see cref="System.Diagnostics.Stopwatch.GetTimestamp"/> the prefill began at; the result's prefill time
    /// runs from it to the
    /// first sampled token. Null starts it at this call.</param>
    internal static VisionGeneration DecodeReply(float[] firstLogits, Func<int, float[]> step, SamplerChain sampler,
        IReadOnlySet<int> stops, int maxTokens,
        IOutputParser parser, Action<ParsedEvent>? onEvent, int promptTokens, CancellationToken cancel, Func<bool>? halted = null,
            long? started = null)
    {
        long prefillStarted = started ?? System.Diagnostics.Stopwatch.GetTimestamp();
        bool haltedByCaller = false;
        Action<ParsedEvent> emit = onEvent ?? (static _ => { });
        List<int> history = [];
        int token = sampler.Next(firstLogits, history);
        double prefillMs = System.Diagnostics.Stopwatch.GetElapsedTime(prefillStarted).TotalMilliseconds;
        long decodeStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        for (int i = 0; i < maxTokens && !stops.Contains(token); i++)
        {
            cancel.ThrowIfCancellationRequested();
            parser.Push(token, emit);
            history.Add(token);
            if (halted?.Invoke() == true)
            {
                haltedByCaller = true;
                break;
            }
            if (i + 1 == maxTokens) break;
            token = sampler.Next(step(token), history);
        }
        parser.Finish(emit);
        return new VisionGeneration(parser.Result.Content, StoppedOnToken: haltedByCaller || stops.Contains(token))
        {
            PromptTokens = promptTokens, Tokens = history.Count, Reasoning = parser.Result.Reasoning,
            PrefillMilliseconds = prefillMs, DecodeMilliseconds = System.Diagnostics.Stopwatch.GetElapsedTime(decodeStarted).TotalMilliseconds,
        };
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
