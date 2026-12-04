namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>A conversation call refused for the session's state, not for a fault: another call is running, the conversation has ended or failed,
/// or its Intent context is full. An HTTP host answers it as a conflict.</summary>
public sealed class DuoConversationStateException(string message) : InvalidOperationException(message);
