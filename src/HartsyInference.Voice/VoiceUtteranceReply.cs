using HartsyInference.Engine.Requests;

namespace HartsyInference.Voice;

/// <summary>Answers one recognized microphone turn. The host owns tool authorization, dispatch and round limits.
/// Return visible text deltas and paired tool call/result events for the session to record. The session never runs
/// those calls locally. Stop generating and cancel pending approvals when <paramref name="cancel"/> is signalled.</summary>
/// <param name="turnId">The current turn within this session.</param>
/// <param name="samples">The recognizer's mono 16 kHz input, borrowed until stream disposal.</param>
/// <param name="history">Earlier exchanges (including typed text and keypad messages) within the history budget, excluding the new utterance,
/// system instructions and tool data. Supply the responder's instructions and tool permissions independently.</param>
/// <param name="cancel">Cancelled on interruption or hangup.</param>
public delegate IAsyncEnumerable<TextChunk> VoiceUtteranceReply(int turnId, ReadOnlyMemory<float> samples,
    IReadOnlyList<TextMessage> history, CancellationToken cancel);
