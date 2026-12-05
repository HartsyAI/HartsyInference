namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>A Duo conversation's speech recogniser was found on disk but did not open as the model it was named as. The message names no path,
/// since it can reach an HTTP client; the server log has the cause.</summary>
public sealed class DuoSpeechModelException(string message, Exception? inner = null) : Exception(message, inner);