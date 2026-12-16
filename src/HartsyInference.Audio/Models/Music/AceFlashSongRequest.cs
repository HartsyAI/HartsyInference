namespace HartsyInference.Audio.Models.Music;

/// <summary>What the ACE Music V1 Flash language model writes a song from. A field left null is the model's to choose.</summary>
public sealed record AceFlashSongRequest
{
    /// <summary>The style, mood, instruments and voice in plain words.</summary>
    public required string Caption { get; init; }

    /// <summary>The words, with section tags such as <c>[Verse]</c>; null, blank or only tags makes an instrumental. Description, words and their headings together must fit
    /// <see cref="AceFlashPrompt.MaxUserCharacters"/> characters.</summary>
    public string? Lyrics { get; init; }

    public int Seed { get; init; }

    /// <summary>The length in seconds, up to <see cref="AceFlashSongWriter.MaxSeconds"/>.</summary>
    public double? Duration { get; init; }

    /// <summary>Quarter notes per minute, 1 to 300.</summary>
    public int? Bpm { get; init; }

    /// <summary>The key as the plan spells it, such as <c>F# minor</c>.</summary>
    public string? KeyScale { get; init; }

    /// <summary>Beats in a bar, such as <c>4</c>.</summary>
    public string? TimeSignature { get; init; }

    /// <summary>The language of the words as a code of two or three letters, such as <c>en</c>.</summary>
    public string? Language { get; init; }

    /// <summary>Lets the model write a score before the music, which then follows it. Off, as both of upstream's clients have it; only the
    /// defaults in their <c>options.py</c> have it on.</summary>
    public bool WriteScore { get; init; }

    public AceFlashSampling PlanSampling { get; init; } = AceFlashSampling.Plan;

    public AceFlashSampling ScoreSampling { get; init; } = AceFlashSampling.Score;

    public AceFlashSampling MusicSampling { get; init; } = AceFlashSampling.Music;
}
