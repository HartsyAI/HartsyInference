using HartsyInference.LLM.ChatTemplates;

namespace HartsyInference.Engine.Services;

/// <summary>Visible reply text and unique proposals for the host to approve. TokenCount includes the stop token when present.</summary>
/// <remarks>A token limit, malformed reply or interrupted call never releases proposals.</remarks>
public sealed record FishThinkerReply(string Text, IReadOnlyList<ChatToolCall> Proposals, int TokenCount,
    bool ReachedTokenLimit, bool Malformed, bool TruncatedCall, int DuplicateCalls);
