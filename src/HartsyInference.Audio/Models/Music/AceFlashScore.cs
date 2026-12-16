namespace HartsyInference.Audio.Models.Music;

/// <summary>What opens and ends the ABC score in the text of the ACE Music V1 Flash language model. Neither is a token of its own.</summary>
internal static class AceFlashScore
{
    internal const string Start = "<abc>", End = "</abc>";
}
