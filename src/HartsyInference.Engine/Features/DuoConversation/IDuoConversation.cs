using HartsyInference.Diffusion.Models.Duo;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>What a driver needs of an open Duo conversation (<see cref="DuoConversationSession"/>): push turns, pull chunks, end it. One call at a
/// time, as the session enforces.</summary>
public interface IDuoConversation
{
    /// <summary>The next chunk on the conversation clock.</summary>
    int NextChunk { get; }

    /// <summary>Why the conversation can take no more turns, or null while it can.</summary>
    string? EndReason { get; }

    /// <summary>Turns skipped for carrying no usable word.</summary>
    int SkippedTurns { get; }

    /// <summary>Turns pushed and not yet begun.</summary>
    int QueuedTurns { get; }

    /// <summary>True when the conversation has a recogniser, so spoken turns can be pushed.</summary>
    bool CanHearSpeech { get; }

    /// <inheritdoc cref="DuoConversationSession.Push"/>
    void Push(DuoUserTurn turn, CancellationToken cancel = default);

    /// <inheritdoc cref="DuoConversationSession.Next"/>
    DuoConversationChunk? Next(Action<int>? onStep = null, CancellationToken cancel = default);

    /// <inheritdoc cref="DuoConversationSession.End"/>
    DuoStreamOutput End(CancellationToken cancel = default);
}
