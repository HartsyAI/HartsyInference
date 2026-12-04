namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>Tuning of a <see cref="DuoConversationSession"/> that is not a model setting.</summary>
public sealed record DuoConversationOptions
{
    /// <summary>Seconds each word of a text turn takes when the turn gives no duration: about 150 words a minute, the pace the synthetic Intent
    /// chats use. The word sounds for 85% of its slot.</summary>
    public double TextWordSeconds { get; init; } = 0.4;

    /// <summary>Silent chunks the session renders before a turn that starts later than the conversation stands, at most. A gap past this is
    /// shortened to it, so a script with long pauses does not render minutes of listening.</summary>
    public int MaxLeadingChunks { get; init; } = 8;

    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (!double.IsFinite(TextWordSeconds) || TextWordSeconds <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(TextWordSeconds), TextWordSeconds, "Must be a positive number of seconds.");
        }
        ArgumentOutOfRangeException.ThrowIfNegative(MaxLeadingChunks);
    }
}
