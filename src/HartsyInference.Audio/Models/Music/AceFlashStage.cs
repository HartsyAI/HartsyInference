namespace HartsyInference.Audio.Models.Music;

/// <summary>What the ACE Music V1 Flash language model is writing.</summary>
public enum AceFlashStage
{
    /// <summary>The song's description, tempo, key, metre, language and length.</summary>
    Plan,

    /// <summary>The music tokens, 25 for a second of audio.</summary>
    Music,
}
