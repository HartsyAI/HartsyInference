using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>Muse Glimmer has reasoning strength levels but no off switch. Start a direct reply in its user channel.</summary>
internal sealed class MuseGlimmerChatTemplate(IChatTemplate template) : IChatTemplate
{
    /// <inheritdoc/>
    public string Name => template.Name;

    /// <inheritdoc/>
    public string? Source => template.Source;

    /// <inheritdoc/>
    public ControlTokenMarkers? ResponseMarkers => template.ResponseMarkers;

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking = null)
        => Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools: null);

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools)
        => Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools, reasoningEffort: null);

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, int? reasoningEffort)
        => addGenerationPrompt && DirectAnswer(enableThinking, tools)
            ? EncodeAnswer(template, tokenizer, messages)
            : template.Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools, reasoningEffort);

    /// <summary>Tool calls need the model to choose its own recipient after the assistant role.</summary>
    internal static bool DirectAnswer(bool? enableThinking, IReadOnlyList<ToolSpec>? tools)
        => enableThinking == false && tools is not { Count: > 0 };

    /// <summary>Render the template's own empty assistant turn, verify its recipient and remove only the closing token.</summary>
    internal static int[] EncodeAnswer(IChatTemplate template, ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages)
    {
        int[] ids = template.Encode(tokenizer, [.. messages, ChatMessage.Assistant("")], addGenerationPrompt: false);
        int[] header = SpecialLiteralEscaper.EncodeRendered("<|start|>assistant to=user<|message|>", tokenizer);
        if (ids.Length <= header.Length || ids[^1] != tokenizer.SpecialId("<|eot|>")
            || !ids.AsSpan(ids.Length - header.Length - 1, header.Length).SequenceEqual(header))
            throw new InvalidOperationException("Muse Glimmer did not render a user-facing assistant answer header.");
        return ids[..^1];
    }
}
