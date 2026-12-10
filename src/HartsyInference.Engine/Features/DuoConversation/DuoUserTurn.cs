using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>One user turn of a Duo conversation: what the user says, starting <see cref="StartSeconds"/> into the conversation, as text or as
/// 16 kHz mono speech. A turn that starts while the assistant is still replying interrupts the reply at the next block boundary.</summary>
public sealed record DuoUserTurn
{
    /// <summary>Longest turn, spoken or typed, in seconds.</summary>
    public const double MaxSeconds = 600;

    /// <summary>Most characters of a typed turn.</summary>
    public const int MaxTextCharacters = 4000;

    private DuoUserTurn(double startSeconds, string? text, float[]? speech, double? seconds)
    {
        if (!double.IsFinite(startSeconds) || startSeconds < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(startSeconds), startSeconds, "A turn starts at a finite time of 0 s or later.");
        }
        StartSeconds = startSeconds;
        Text = text;
        Speech = speech;
        Seconds = seconds;
    }

    /// <summary>When the user starts the turn, in seconds from the start of the conversation.</summary>
    public double StartSeconds { get; }

    /// <summary>The words of a text turn; null for a speech turn.</summary>
    public string? Text { get; }

    /// <summary>The audio of a speech turn, mono in [-1, 1] at <see cref="IDuoUserSpeechTranscriber.SampleRate"/>; null for a text turn.</summary>
    public float[]? Speech { get; }

    /// <summary>How long the user speaks a text turn; null spreads the words at <see cref="DuoConversationOptions.TextWordSeconds"/> each.</summary>
    public double? Seconds { get; }

    /// <summary>A typed turn. Its words get synthetic times, spread evenly over <paramref name="seconds"/>, since no recogniser hears them.</summary>
    /// <exception cref="ArgumentException">The text is empty, or the duration is not positive.</exception>
    public static DuoUserTurn FromText(double startSeconds, string text, double? seconds = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        if (text.Length > MaxTextCharacters)
        {
            throw new ArgumentException($"A typed turn holds at most {MaxTextCharacters} characters; got {text.Length}.", nameof(text));
        }
        if (seconds is double s && (!double.IsFinite(s) || s <= 0 || s > MaxSeconds))
        {
            throw new ArgumentOutOfRangeException(nameof(seconds), seconds, $"A text turn lasts more than 0 and at most {MaxSeconds} seconds.");
        }
        return new DuoUserTurn(startSeconds, text.Trim(), null, seconds);
    }

    /// <summary>A spoken turn: 16 kHz mono samples that the conversation's recogniser transcribes chunk by chunk.</summary>
    /// <exception cref="ArgumentException">The audio is empty or holds a value that is not finite.</exception>
    public static DuoUserTurn FromSpeech(double startSeconds, float[] pcm16k)
    {
        ArgumentNullException.ThrowIfNull(pcm16k);
        if (pcm16k.Length == 0)
        {
            throw new ArgumentException("A speech turn needs audio.", nameof(pcm16k));
        }
        if (pcm16k.Length > MaxSeconds * IDuoUserSpeechTranscriber.SampleRate)
        {
            double seconds = pcm16k.Length / (double)IDuoUserSpeechTranscriber.SampleRate;
            throw new ArgumentException($"A speech turn lasts at most {MaxSeconds} seconds; got {seconds:F1}.", nameof(pcm16k));
        }
        foreach (float v in pcm16k)
        {
            if (!float.IsFinite(v))
            {
                throw new ArgumentException("The speech holds a value that is not finite.", nameof(pcm16k));
            }
        }
        return new DuoUserTurn(startSeconds, null, pcm16k, pcm16k.Length / (double)IDuoUserSpeechTranscriber.SampleRate);
    }
}
