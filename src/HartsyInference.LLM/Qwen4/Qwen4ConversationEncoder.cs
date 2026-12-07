using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Qwen4 prompt encoder for the engine's chat path: renders the subset <see cref="Qwen4ChatEncoder"/> builds (system, user, assistant turns,
/// reasoning effort, generation prompt) and tokenizes it with the control tokens recognised.</summary>
/// <remarks>Thinking maps to reasoning effort <c>high</c>, and no thinking to <c>off</c>. An image block in a user turn becomes
/// <c>&lt;|vision_start|&gt;</c>, one placeholder per merged token, <c>&lt;|vision_end|&gt;</c>; the placeholders' rows are filled by the model.
/// Tools and video input are refused by name. Image blocks are refused unless a vision layout was given.</remarks>
public sealed class Qwen4ConversationEncoder : IConversationEncoder
{
    private const string ReasoningOpen = "<think>";
    private const string ReasoningClose = "</think>";
    private const string ToolCallOpen = "<tool_call>";
    private const string ToolCallClose = "</tool_call>";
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
    public IOutputParser CreateParser(ILlmTokenizer tokenizer, OutputParserState state)
    {
        ControlTokenMarkers markers = new()
        {
            ReasoningOpen = ReasoningOpen,
            ReasoningClose = ReasoningClose,
            ToolCallOpen = ToolCallOpen,
            ToolCallClose = ToolCallClose,
            Stops = [EndOfTurn, EndOfText],
        };
        return new ControlTokenOutputParser(tokenizer, markers, state);
    }

    private static (IReadOnlyList<Qwen4ChatEncoder.Segment> Segments, List<int> ImageOrder) Render(IReadOnlyList<ChatMessage> messages,
        EncodeOptions options, Qwen4ChatEncoder.VisionLayout? vision)
    {
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Tools is { Count: > 0 }) throw new NotSupportedException("Qwen4 tool calls are not built yet; the chat encoder refuses tools by name.");
        List<int> imageOrder = [];
        List<Qwen4ChatEncoder.Message> turns = [];
        foreach (ChatMessage m in messages)
        {
            if (m.Blocks is null || m.Blocks.All(b => b is TextBlock))
            {
                turns.Add(new Qwen4ChatEncoder.Message(m.Role, m.Content));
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
            turns.Add(new Qwen4ChatEncoder.Message(m.Role, null, null, pieces));
        }
        string effort = options.Thinking ? "high" : "off";
        return (Qwen4ChatEncoder.Encode(turns, effort, options.AddGenerationPrompt, vision: vision), imageOrder);
    }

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
