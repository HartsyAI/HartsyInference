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
}
