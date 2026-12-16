using HartsyInference.Core.Exceptions;

namespace HartsyInference.Engine.Requests;

/// <summary>A model's reply could not be turned into what the model is for (an image-to-SVG model wrote no well-formed SVG document). The reply as written
/// stays on the exception, so a caller can look at it; the message names the reason and never holds the reply.</summary>
public sealed class UnusableReplyException : HartsyInferenceException
{
    /// <summary>Creates the exception.</summary>
    /// <param name="message">Why the reply is unusable.</param>
    /// <param name="rawText">The reply as the model wrote it.</param>
    /// <param name="stop">How the generation ended.</param>
    /// <param name="completionTokens">How many tokens the reply took.</param>
    public UnusableReplyException(string message, string rawText, StopReason stop, int completionTokens) : base(message)
    {
        RawText = rawText;
        Stop = stop;
        CompletionTokens = completionTokens;
    }

    /// <summary>The reply as the model wrote it.</summary>
    public string RawText { get; }

    /// <summary>How the generation ended: <see cref="StopReason.Length"/> when it reached its token limit.</summary>
    public StopReason Stop { get; }

    /// <summary>How many tokens the reply took.</summary>
    public int CompletionTokens { get; }
}
