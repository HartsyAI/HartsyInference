namespace HartsyInference.Audio.Notation;

/// <summary>What to do when an instrumental note sounds under a vocal note.</summary>
public enum OverlapPolicy
{
    /// <summary>The vocal note wins: the instrumental note keeps only the parts outside it.</summary>
    Vocal,

    /// <summary>Refuse the conversion.</summary>
    Error,
}
