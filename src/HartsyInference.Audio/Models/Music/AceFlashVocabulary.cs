namespace HartsyInference.Audio.Models.Music;

/// <summary>Where the ids of the ACE Music V1 Flash language model lie: text, then the control tokens, then 32,768 music tokens in order.</summary>
/// <param name="TextEnd"><c>&lt;|endoftext|&gt;</c>, the first id past ordinary text; it ends a stage.</param>
/// <param name="TurnEnd"><c>&lt;|im_end|&gt;</c>, which also ends a stage.</param>
/// <param name="PlanEnd"><c>&lt;/think&gt;</c>, which ends the plan.</param>
/// <param name="FirstMusic">The id of music token 0.</param>
internal sealed record AceFlashVocabulary(int TextEnd, int TurnEnd, int PlanEnd, int FirstMusic)
{
    /// <summary>Music tokens in the codebook.</summary>
    internal const int MusicTokens = 32_768;

    /// <summary>One past the last id.</summary>
    internal int Size => FirstMusic + MusicTokens;

    internal bool IsMusic(int id) => id >= FirstMusic && id < Size;

    internal bool Ends(AceFlashStage stage, int id) => id == TextEnd || id == TurnEnd || (stage == AceFlashStage.Plan && id == PlanEnd);

    /// <summary>The run of ids a stage draws from; <see cref="Allow"/> removes the ones inside it that it may not write.</summary>
    internal (int First, int Count) Window(AceFlashStage stage) => stage switch
    {
        AceFlashStage.Plan => (0, FirstMusic),
        AceFlashStage.Score => (0, TextEnd),
        _ => (TextEnd, Size - TextEnd),
    };

    /// <summary>Takes the ids a stage may not write out of the logits of its window: the plan may write anything but music, the score only
    /// ordinary text, the music stage only music and the two end tokens.</summary>
    internal void Allow(AceFlashStage stage, Span<float> logits)
    {
        if (stage != AceFlashStage.Music) return;
        for (int id = TextEnd; id < FirstMusic; id++)
        {
            if (id != TextEnd && id != TurnEnd) logits[id - TextEnd] = float.NegativeInfinity;
        }
    }
}
