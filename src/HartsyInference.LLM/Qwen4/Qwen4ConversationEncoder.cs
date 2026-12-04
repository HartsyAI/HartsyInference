using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Qwen4 prompt encoder for the engine's chat path: renders the subset <see cref="Qwen4ChatEncoder"/> builds (system, user, assistant turns,
/// reasoning effort, generation prompt) and tokenizes it with the control tokens recognised.</summary>
/// <remarks>Thinking maps to reasoning effort <c>high</c>, and no thinking to <c>off</c>. Tools and image blocks are refused by name, not dropped.</remarks>
public sealed class Qwen4ConversationEncoder : IConversationEncoder
{
    private const string ReasoningOpen = "<think>";
    private const string ReasoningClose = "</think>";
    private const string ToolCallOpen = "<tool_call>";
    private const string ToolCallClose = "</tool_call>";
    private const string EndOfTurn = "<|im_end|>";
    private const string EndOfText = "<|endoftext|>";

    /// <inheritdoc />
    public string Name => "qwen4";

    /// <inheritdoc />
    public EncodedConversation Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, EncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Render(messages, options);
        int[] ids = Qwen4ChatEncoder.Tokenize(segments, tokenizer);
        bool reasoningOpen = ReasoningIsOpen(segments);
        bool[] none = new bool[ids.Length];
        return new EncodedConversation(ids, [], none, (bool[])none.Clone(), ids.Length, new ParserInitialState(reasoningOpen));
    }

    /// <inheritdoc />
    public ParserInitialState ResolveParserState(IReadOnlyList<ChatMessage> messages, EncodeOptions options) =>
        new(ReasoningIsOpen(Render(messages, options)));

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

    private static IReadOnlyList<Qwen4ChatEncoder.Segment> Render(IReadOnlyList<ChatMessage> messages, EncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Tools is { Count: > 0 }) throw new NotSupportedException("Qwen4 tool calls are not built yet; the chat encoder refuses tools by name.");
        List<Qwen4ChatEncoder.Message> turns = [];
        foreach (ChatMessage m in messages)
        {
            if (m.Blocks?.Any(b => b is not HartsyInference.LLM.ChatTemplates.TextBlock) == true)
                throw new NotSupportedException("Qwen4 image input is not built yet; the chat encoder refuses image blocks by name.");
            turns.Add(new Qwen4ChatEncoder.Message(m.Role, m.Content));
        }
        string effort = options.Thinking ? "high" : "off";
        return Qwen4ChatEncoder.Encode(turns, effort, options.AddGenerationPrompt);
    }

    private static bool ReasoningIsOpen(IReadOnlyList<Qwen4ChatEncoder.Segment> segments) =>
        Qwen4ChatEncoder.RenderText(segments).TrimEnd().EndsWith(ReasoningOpen, StringComparison.Ordinal);
}
