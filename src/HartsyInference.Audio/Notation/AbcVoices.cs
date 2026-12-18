namespace HartsyInference.Audio.Notation;

/// <summary>The two voices of the dialect and the header lines that declare them.</summary>
public static class AbcVoices
{
    /// <summary>The two voice ids, in the order they are written.</summary>
    public static readonly string[] Ids = ["Vocal", "Ins"];

    /// <summary>The header line that declares the voice of the same index in <see cref="Ids"/>.</summary>
    public static readonly IReadOnlyList<string> Definitions =
    [
        "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"",
        "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"",
    ];

    /// <summary>The id of a voice.</summary>
    public static string IdOf(ScoreVoiceName voice) => Ids[(int)voice];
}
