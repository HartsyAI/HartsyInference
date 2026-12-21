namespace HartsyInference.Audio.Tests.Notation;

/// <summary>Builds small scores in the dialect, as the reference's own tests do.</summary>
internal static class AbcScoreText
{
    internal static string Score(string vocal, string ins = "Z|", string meter = "4/4", string key = "C", string extra = "")
        => "X:1\nT:\nM:" + meter + "\nL:1/32\nQ:1/4=88\n"
            + "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
            + "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n"
            + "K:" + key + "\n% verse\nV: Vocal\n" + vocal + "\nV: Ins\n" + ins + "\n" + extra;
}
