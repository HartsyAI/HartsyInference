using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Qwen4 prompt encoder for the engine's chat path: renders what <see cref="Qwen4ChatEncoder"/> builds (system, user, assistant and tool turns,
/// tools, reasoning effort, generation prompt), tokenizes it with the control tokens recognised, and parses replies into reasoning, content and tool calls.</summary>
/// <remarks>Reasoning effort comes from <see cref="EffortOf"/>. An image block in a user turn becomes <c>&lt;|vision_start|&gt;</c>, one placeholder per
/// merged token, <c>&lt;|vision_end|&gt;</c>; the placeholders' rows are filled by the model. Video input and tool namespaces are refused by name.
/// Image blocks are refused unless a vision layout was given.</remarks>
public sealed class Qwen4ConversationEncoder : IConversationEncoder
{
    private const string ReasoningOpen = "<think>";
    private const string ReasoningClose = "</think>";
    private const string EndOfTurn = "<|im_end|>";
    private const string EndOfText = "<|endoftext|>";

    private readonly Qwen4ChatEncoder.VisionLayout? _vision;

    /// <summary>An encoder that refuses image blocks.</summary>
    public Qwen4ConversationEncoder() : this(null) { }

    /// <param name="vision">The image control ids. Null refuses image blocks by name.</param>
    public Qwen4ConversationEncoder(Qwen4ChatEncoder.VisionLayout? vision) => _vision = vision;

    /// <inheritdoc />
    public string Name => "qwen4";

    /// <inheritdoc />
    public EncodedConversation Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, EncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        (IReadOnlyList<Qwen4ChatEncoder.Segment> segments, List<int> imageOrder) = Render(messages, options, _vision);
        int[] ids = Qwen4ChatEncoder.Tokenize(segments, tokenizer);
        bool reasoningOpen = ReasoningIsOpen(segments);
        bool[] image = new bool[ids.Length];
        List<ImageSpan> spans = [];
        if (_vision is { } v) spans = ImageSpansOf(ids, imageOrder, options, v.ImagePad, image);
        return new EncodedConversation(ids, spans, image, (bool[])image.Clone(), ids.Length, new ParserInitialState(reasoningOpen));
    }

    /// <inheritdoc />
    public ParserInitialState ResolveParserState(IReadOnlyList<ChatMessage> messages, EncodeOptions options) =>
        new(ReasoningIsOpen(Render(messages, options, _vision).Segments));

    /// <inheritdoc />
    public IOutputParser CreateParser(ILlmTokenizer tokenizer, OutputParserState state) => CreateParser(tokenizer, state, tools: null);

    /// <inheritdoc />
    public IOutputParser CreateParser(ILlmTokenizer tokenizer, OutputParserState state, IReadOnlyList<ToolSpec>? tools)
    {
        ControlTokenMarkers markers = new()
        {
            ReasoningOpen = ReasoningOpen,
            ReasoningClose = ReasoningClose,
            ToolCallOpen = Qwen4ChatEncoder.ToolCallOpen,
            ToolCallClose = Qwen4ChatEncoder.ToolCallClose,
            Stops = [EndOfTurn, EndOfText],
        };
        return new ControlTokenOutputParser(tokenizer, markers, state, new Qwen4ToolCallReader(tools).TryRead, Qwen4ToolCallReader.ReadOpenCallName);
    }

    /// <summary>The Qwen4 reasoning effort of a request. An effort asks for thinking even when the thinking switch is unset; the engine's named
    /// efforts map to Qwen4's (<c>low</c>, <c>high</c>, <c>max</c> = <c>xhigh</c>), and no effort with thinking on is the reference default, <c>high</c>.</summary>
    /// <exception cref="NotSupportedException">A numeric effort other than the three named ones: Qwen4 has no scale to place it on.</exception>
    public static string EffortOf(EncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.ReasoningEffort switch
        {
            null => options.Thinking ? "high" : "off",
            EncodeOptions.LowReasoningEffort => "low",
            EncodeOptions.HighReasoningEffort => "high",
            EncodeOptions.MaxReasoningEffort => "xhigh",
            int other => throw new NotSupportedException(
                $"Qwen4 reasoning effort {other} is refused by name: Qwen4 takes low, high or max (its xhigh), or thinking off."),
        };
    }

    private static (IReadOnlyList<Qwen4ChatEncoder.Segment> Segments, List<int> ImageOrder) Render(IReadOnlyList<ChatMessage> messages,
        EncodeOptions options, Qwen4ChatEncoder.VisionLayout? vision)
    {
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(options);
        List<int> imageOrder = [];
        List<Qwen4ChatEncoder.Message> turns = [];
        foreach (ChatMessage m in messages)
        {
            if (m.Blocks is null || m.Blocks.All(b => b is TextBlock))
            {
                turns.Add(Turn(m, m.Content, pieces: null));
                continue;
            }
            List<Qwen4ChatEncoder.Piece> pieces = [];
            foreach (ContentBlock block in m.Blocks)
            {
                switch (block)
                {
                    case TextBlock text:
                        pieces.Add(new Qwen4ChatEncoder.Piece(text.Text));
                        break;
                    case ImageBlock image:
                        if (m.Role != "user")
                            throw new NotSupportedException("Qwen4 image input is built in user turns only; an assistant image block is refused by name.");
                        if (vision is null)
                            throw new NotSupportedException("Qwen4 image input is not wired into the engine's text path: this encoder has no vision layout, so an image block is refused by name.");
                        if (options.Images is null || image.ImageIndex < 0 || image.ImageIndex >= options.Images.Count)
                            throw new ArgumentException($"Image {image.ImageIndex} has no grid in the encode options.", nameof(options));
                        imageOrder.Add(image.ImageIndex);
                        pieces.Add(new Qwen4ChatEncoder.Piece(null, MergedTokens(options.Images[image.ImageIndex])));
                        break;
                    case VideoBlock:
                        throw new NotSupportedException("Qwen4 video input is not built: the chat encoder refuses VideoBlock by name.");
                    default:
                        throw new NotSupportedException($"Qwen4 does not take {block.GetType().Name} input.");
                }
            }
            turns.Add(Turn(m, null, pieces));
        }
        // DropThinking null keeps the reference default (preserve_thinking=True); only an explicit request drops earlier reasoning.
        bool preserveThinking = options.DropThinking != true;
        List<string>? tools = options.Tools?.Select(t => t.Json).ToList();
        return (Qwen4ChatEncoder.Encode(turns, EffortOf(options), options.AddGenerationPrompt, preserveThinking, tools, vision), imageOrder);
    }

    /// <summary>One engine message as a protocol turn: its reasoning, the calls an assistant made, and the call a tool result answers.</summary>
    private static Qwen4ChatEncoder.Message Turn(ChatMessage m, string? content, IReadOnlyList<Qwen4ChatEncoder.Piece>? pieces) =>
        new(m.Role, content, m.ReasoningContent, pieces)
        {
            ToolCalls = m.ToolCalls?.Select(c => new Qwen4ChatEncoder.ToolCall(c.Id, QualifiedName(c), c.ArgumentsJson)).ToList(),
            ToolCallId = m.ToolCallId,
        };

    /// <summary>A call's name; Qwen4 has no tool namespaces, so a namespaced call is refused by name rather than renamed.</summary>
    private static string QualifiedName(ChatToolCall call) => call.Namespace is { Length: > 0 }
        ? throw new NotSupportedException($"Qwen4 has no tool namespaces; the call '{call.Name}' in namespace '{call.Namespace}' is refused by name.")
        : call.Name;

    /// <summary>The image spans of the placeholder runs, in the order their images were rendered; marks each run's positions in <paramref name="mask"/>.</summary>
    private static List<ImageSpan> ImageSpansOf(int[] ids, List<int> imageOrder, EncodeOptions options, int imagePad, bool[] mask)
    {
        List<ImageSpan> spans = [];
        int next = 0;
        for (int i = 0; i < ids.Length;)
        {
            if (ids[i] != imagePad) { i++; continue; }
            int start = i;
            while (i < ids.Length && ids[i] == imagePad) i++;
            if (next >= imageOrder.Count) throw new InvalidOperationException("The prompt holds more image runs than images were rendered.");
            int index = imageOrder[next++];
            ImageGrid grid = options.Images![index];
            spans.Add(new ImageSpan(index, start, i - start, grid));
            for (int j = start; j < i; j++) mask[j] = true;
        }
        if (next != imageOrder.Count) throw new InvalidOperationException("An image was rendered without a placeholder run.");
        return spans;
    }

    /// <summary>The placeholder count of one image: its merged grid's <c>Width · Height</c> (columns times rows), one per merged token.
    /// Qwen4 emits no row separators, so <see cref="ImageGrid.TokenCount"/> (the row-newline convention of another family) does not apply here.</summary>
    public static int MergedTokens(ImageGrid grid) => grid.Width * grid.Height;

    private static bool ReasoningIsOpen(IReadOnlyList<Qwen4ChatEncoder.Segment> segments) =>
        Qwen4ChatEncoder.RenderText(segments).TrimEnd().EndsWith(ReasoningOpen, StringComparison.Ordinal);
}
