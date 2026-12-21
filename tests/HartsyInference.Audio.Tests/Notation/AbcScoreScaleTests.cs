using System.Diagnostics;
using System.Text;
using HartsyInference.Audio.Notation;
using Xunit;
using static HartsyInference.Audio.Tests.Notation.AbcScoreText;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>A score near the size limit finishes in seconds, and a bar that would spell millions of length tokens is refused first.</summary>
public sealed class AbcScoreScaleTests
{
    private const string Header = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=88\n"
        + "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:C\n";

    private const string Group = "V: Vocal\n\"C\"z8D8z8F8|\"C\"z8D8z8F8|\"C\"z8D8z8F8|\"C\"z8D8z8F8|\nV: Ins\nC32|C32|C32|C32|\n";

    private static string Big(int groups)
    {
        StringBuilder text = new StringBuilder(Header);
        for (int i = 0; i < groups; i++) text.Append("% verse\n").Append(Group);
        return text.ToString();
    }

    [Fact]
    public void Instrumental_OfAScoreNearTheLimit_FinishesInSeconds_AndStartsWithTheSmallResult()
    {
        string big = Big(2150);
        Assert.InRange(big.Length, 190_000, 200_000);
        Stopwatch watch = Stopwatch.StartNew();
        InstrumentalResult result = AbcInstrumentalizer.Convert(big);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(3), $"took {watch.Elapsed}"); // measured 0.37 s
        Assert.Equal(2150 * 8, result.VocalNotes);
        Assert.Equal(2150 * 4, result.InsNotes);
        string small = AbcInstrumentalizer.Convert(Big(3)).Text;
        Assert.StartsWith(small, result.Text, StringComparison.Ordinal);
    }

    [Fact]
    public void Parse_StripAndCompare_OfAScoreNearTheLimit_FinishInSeconds()
    {
        string big = Big(2150);
        Stopwatch watch = Stopwatch.StartNew();
        AbcScore score = AbcScoreParser.Parse(big);
        string stripped = AbcChordStripper.Strip(big, null);
        Assert.True(AbcScoreComparer.Compare(score, AbcScoreParser.Parse(stripped)).Match);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(2), $"took {watch.Elapsed}"); // measured 0.17 s
    }

    [Fact]
    public void Write_RefusesADurationThatWouldOverflowTheScoreLength()
    {
        ScoreBarSpec[] bars = [new ScoreBarSpec(4, 4, "C", null)];
        ScoreNote[] notes = [new ScoreNote(0, 60, long.MaxValue, new SourceRange(1, 1, 1, 2))];
        ArgumentException error = Assert.Throws<ArgumentException>(() => AbcScoreWriter.Write(88, bars, notes, []));
        Assert.Contains("outside the score", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Write_RefusesASectionLabelWithALineBreak_RatherThanInjectingScoreLines()
    {
        ScoreBarSpec[] bars = [new ScoreBarSpec(4, 4, "C", "Verse\nV: Ins")];
        ScoreNote[] notes = [new ScoreNote(0, 60, 256, new SourceRange(1, 1, 1, 2))];
        ArgumentException error = Assert.Throws<ArgumentException>(() => AbcScoreWriter.Write(88, bars, notes, []));
        Assert.Contains("line break", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Write_RefusesABarThatNeedsMoreThanTheTokenBudget_BeforeBuildingThem()
    {
        ScoreBarSpec[] bars = [new ScoreBarSpec(999_999_999, 1, "C", null)];
        ScoreNote[] notes = [new ScoreNote(0, 60, 256, new SourceRange(1, 1, 1, 2))];
        ScoreChord[] chords = [new ScoreChord(0, "C", new SourceRange(1, 1, 1, 2))];
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => AbcScoreWriter.Write(88, bars, notes, chords));
        Assert.Contains("4096 length tokens", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Instrumental_RefusesAChordCarriedIntoAHugeBar()
    {
        string text = Score("\"C\"C32|", "C32|", extra: "V: Vocal\nM:999999999/1\nZ|\nV: Ins\nM:999999999/1\nZ|\n");
        Assert.True(AbcScoreParser.Validate(text).IsValid);
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => AbcInstrumentalizer.Convert(text));
        Assert.Contains("length tokens", error.Message, StringComparison.Ordinal);
        Assert.Contains("Bar 2", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TrySplit_RefusesBeforeAddingAnything_AndNeverOverflows()
    {
        List<int> parts = [];
        Assert.False(AbcDurations.TrySplit(long.MaxValue, parts, 4096));
        Assert.False(AbcDurations.TrySplit(48L * 4097, parts, 4096));
        Assert.Empty(parts);
        Assert.False(AbcDurations.TrySplit(0, parts));
        Assert.False(AbcDurations.TrySplit(-5, parts));
        Assert.True(AbcDurations.TrySplit(48L * 4096 + 47, parts, 4096));
        Assert.Equal(48L * 4096 + 47, parts.Sum(p => (long)p));
        Assert.Equal(4096 + 3, parts.Count);
    }
}
