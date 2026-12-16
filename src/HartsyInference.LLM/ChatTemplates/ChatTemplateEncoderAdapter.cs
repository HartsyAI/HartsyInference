using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>Exposes an <see cref="IConversationEncoder"/> through <see cref="IChatTemplate"/> so existing callers keep working; only the ids are returned.</summary>
public sealed class ChatTemplateEncoderAdapter : IChatTemplate
{
    private readonly IConversationEncoder _encoder;

    /// <summary>Wraps <paramref name="encoder"/>.</summary>
    public ChatTemplateEncoderAdapter(IConversationEncoder encoder)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        _encoder = encoder;
    }

    /// <inheritdoc />
    public string Name => _encoder.Name;

    /// <inheritdoc />
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt,
        bool? enableThinking = null)
        => Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools: null);

    /// <inheritdoc />
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt,
        bool? enableThinking, IReadOnlyList<ToolSpec>? tools)
        => _encoder.Encode(tokenizer, messages, Options(addGenerationPrompt, enableThinking, tools)).Ids;

    /// <inheritdoc />
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt,
        bool? enableThinking, IReadOnlyList<ToolSpec>? tools, int? reasoningEffort)
        => _encoder.Encode(tokenizer, messages, Options(addGenerationPrompt, enableThinking, tools, reasoningEffort)).Ids;

    /// <summary>Builds the parser for completions of the prompt these <paramref name="messages"/> render to (with <paramref name="tools"/> offered, when any).
    /// <paramref name="reasoningEffort"/> must be the one the prompt was encoded with, since an effort can open the think block.</summary>
    public IOutputParser CreateParser(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools = null, int? reasoningEffort = null)
    {
        EncodeOptions options = Options(addGenerationPrompt: true, enableThinking, tools, reasoningEffort);
        ParserInitialState initial = _encoder.ResolveParserState(messages, options);
        return _encoder.CreateParser(tokenizer, initial.ToParserState(), options.Tools);
    }

    /// <summary>The options a chat request encodes with: thinking from <paramref name="enableThinking"/> (off when unset), tools when any, and the effort
    /// unless thinking is explicitly off. Shared by every route that renders a request, so none reads the effort differently.</summary>
    // An explicit thinking-off wins over an effort: an encoder reads an effort as asking for thinking when the switch is unset.
    public static EncodeOptions Options(bool addGenerationPrompt, bool? enableThinking, IReadOnlyList<ToolSpec>? tools, int? reasoningEffort = null) => new()
    {
        AddGenerationPrompt = addGenerationPrompt,
        Thinking = enableThinking ?? false,
        Tools = tools is { Count: > 0 } ? tools : null,
        ReasoningEffort = enableThinking == false ? null : reasoningEffort,
    };
}
