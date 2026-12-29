using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Renders chat turns using the checkpoint's native Tekken controls.</summary>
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
        => EncodeCore(tokenizer, messages, enableThinking, tools, reasoningEffort, 0, 0, null);

    internal (int[] Tokens, int[] Positions) EncodeImage(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages,
        bool? enableThinking, int? reasoningEffort, int rows, int columns)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        List<int> positions = new(checked(rows * columns));
        int[] tokens = EncodeCore(tokenizer, messages, enableThinking, null, reasoningEffort, rows, columns, positions);
        if (positions.Count == 0) throw new InvalidDataException("Mistral 5 requires a user turn for its image.");
        return (tokens, positions.ToArray());
    }

    private static int[] EncodeCore(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, int? reasoningEffort, int rows, int columns, List<int>? imagePositions)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(messages);
        if (tools is { Count: > 0 })
            throw new NotSupportedException("Mistral 5 chat does not support tools.");
        if (enableThinking == false)
            throw new NotSupportedException("Mistral 5 chat does not support disabling reasoning.");

        string? effort = reasoningEffort switch
        {
            null => null,
            >= 1 and <= EncodeOptions.LowReasoningEffort => "low",
            > EncodeOptions.LowReasoningEffort and <= EncodeOptions.HighReasoningEffort => "high",
            > EncodeOptions.HighReasoningEffort and <= EncodeOptions.MaxReasoningEffort => "max",
            _ => throw new ArgumentOutOfRangeException(nameof(reasoningEffort), reasoningEffort,
                $"Reasoning effort must be between 1 and {EncodeOptions.MaxReasoningEffort}."),
        };

        List<int> tokens = [Control("<s>")];
        ChatMessage? imageTurn = imagePositions is null ? null : messages.LastOrDefault(static m => m.Role == "user");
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
                    if (effort is not null)
                    {
                        // Tekken v15 places settings before the first user turn and uses Python JSON spacing.
                        AddDelimited("[MODEL_SETTINGS]", $"{{\"reasoning_effort\": \"{effort}\"}}", "[/MODEL_SETTINGS]");
                        effort = null;
                    }
                    tokens.Add(Control("[INST]"));
                    if (imagePositions is not null && ReferenceEquals(message, imageTurn))
                    {
                        int image = Control("[IMG]"), rowBreak = Control("[IMG_BREAK]"), end = Control("[IMG_END]");
                        for (int row = 0; row < rows; row++)
                        {
                            for (int column = 0; column < columns; column++)
                            {
                                imagePositions.Add(tokens.Count);
                                tokens.Add(image);
                            }
                            tokens.Add(row + 1 == rows ? end : rowBreak);
                        }
                    }
                    tokens.AddRange(tokenizer.EncodeOrdinary(message.Content));
                    tokens.Add(Control("[/INST]"));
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
