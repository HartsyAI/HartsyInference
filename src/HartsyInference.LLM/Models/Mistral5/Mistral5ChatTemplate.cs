using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Renders text-only chat turns using the checkpoint's native Tekken controls.</summary>
internal sealed class Mistral5ChatTemplate : IChatTemplate
{
    public string Name => "mistral5-tekken";

    public ControlTokenMarkers ResponseMarkers { get; } = new()
    {
        ReasoningOpen = "[THINK]",
        ReasoningClose = "[/THINK]",
        Stops = ["</s>"],
    };

    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking = null) =>
        Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools: null);

    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools) =>
        Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools, reasoningEffort: null);

    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, int? reasoningEffort)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(messages);
        if (tools is { Count: > 0 } || enableThinking == false || reasoningEffort.HasValue)
            throw new NotSupportedException("Mistral 5 text chat currently uses default model settings without tools.");

        List<int> tokens = [Control("<s>")];
        foreach (ChatMessage message in messages)
        {
            if (message.Blocks is { Count: > 0 } || message.Tools is { Count: > 0 }
                || message.ToolCalls is { Count: > 0 } || message.ResponseFormatJson is not null || message.Task is not null)
            {
                throw new NotSupportedException("Mistral 5 text chat accepts plain text turns only.");
            }

            switch (message.Role)
            {
                case "system":
                    AddDelimited("[SYSTEM_PROMPT]", message.Content, "[/SYSTEM_PROMPT]");
                    break;
                case "user":
                    AddDelimited("[INST]", message.Content, "[/INST]");
                    break;
                case "assistant":
                    if (!string.IsNullOrEmpty(message.ReasoningContent))
                        AddDelimited("[THINK]", message.ReasoningContent, "[/THINK]");
                    string content = message.WithoutEos ? message.Content.TrimEnd(' ') : message.Content;
                    tokens.AddRange(tokenizer.EncodeOrdinary(content));
                    if (!message.WithoutEos)
                        tokens.Add(Control("</s>"));
                    break;
                default:
                    throw new NotSupportedException($"Mistral 5 text chat does not support the '{message.Role}' role.");
            }
        }

        // The native format continues directly after [/INST] or an explicit assistant prefix.
        return tokens.ToArray();

        void AddDelimited(string open, string content, string close)
        {
            tokens.Add(Control(open));
            tokens.AddRange(tokenizer.EncodeOrdinary(content));
            tokens.Add(Control(close));
        }

        int Control(string marker) => tokenizer.SpecialId(marker)
            ?? throw new InvalidDataException($"Mistral 5 Tekken is missing the '{marker}' control token.");
    }
}
