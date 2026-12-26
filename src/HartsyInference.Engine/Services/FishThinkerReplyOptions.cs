using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Sampling;

namespace HartsyInference.Engine.Services;

/// <summary>Settings for one spoken user turn. The engine appends that turn to the supplied text history.</summary>
public sealed record FishThinkerReplyOptions
{
    public IReadOnlyList<ChatMessage> History { get; init; } = [];
    public IReadOnlyList<ToolSpec> Tools { get; init; } = [];
    public SamplingOptions Sampling { get; init; } = SamplingOptions.GreedyPreset;
    public bool EnableThinking { get; init; }
    public int MaxTokens { get; init; } = 256;

    /// <summary>The completed tool rounds after the microphone input, for the next model invocation.</summary>
    internal IReadOnlyList<ChatMessage> ToolExchange { get; private init; } = [];

    /// <summary>Bind the host's current tool offers and the completed rounds for this spoken turn.</summary>
    /// <param name="tools">Tools the host offers on this round. An empty list allows no proposals.</param>
    /// <param name="exchange">Only the messages appended by the tool loop since the audio turn, in order.
    /// Start empty. Each assistant call group needs one matching result per call, including denials.</param>
    /// <remarks>Replay the same PCM on each invocation. Keep earlier turns in <see cref="History"/>.
    /// The host remains responsible for approving and executing each new proposal.</remarks>
    public FishThinkerReplyOptions WithToolRound(IReadOnlyList<ToolDefinition> tools, IReadOnlyList<TextMessage> exchange)
    {
        ArgumentNullException.ThrowIfNull(tools);
        ArgumentNullException.ThrowIfNull(exchange);
        ChatMessage[] messages = [.. exchange.Select(TextService.ToChatMessage)];
        HashSet<string> seen = new(StringComparer.Ordinal);
        int index = 0;
        while (index < messages.Length)
        {
            ChatMessage assistant = messages[index++];
            if (assistant.Role != "assistant" || assistant.ToolCalls is not { Count: > 0 } calls)
            {
                throw new ArgumentException("Expected an assistant turn with tool calls.", nameof(exchange));
            }
            foreach (ChatToolCall call in calls)
            {
                if (string.IsNullOrWhiteSpace(call.Id) || string.IsNullOrWhiteSpace(call.Name) || !seen.Add(call.Id)
                    || index == messages.Length)
                {
                    throw new ArgumentException("Each tool call needs a unique ID, a name and a result.", nameof(exchange));
                }
                ChatMessage result = messages[index++];
                if (result.Role != "tool" || result.ToolCallId != call.Id || result.ToolCalls is not null
                    || result.Name is not null && result.Name != call.Name)
                {
                    throw new ArgumentException("Tool results must match their calls in order.", nameof(exchange));
                }
            }
        }
        return this with { Tools = TextService.ToToolSpecs(tools) ?? [], ToolExchange = messages };
    }
}
