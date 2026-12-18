using HartsyInference.Audio.Models.SheetSage2;
using HartsyInference.Audio.Notation;
using Xunit;
using static HartsyInference.Audio.Tests.Notation.AbcScoreText;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>Where a problem is reported, how many are, and that one fault never causes a second.</summary>
public sealed class AbcScoreProblemTests
{
    [Fact]
    public void Validate_NamesTheLineAndColumnOfTheToken()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C8 D8 (3E8 F8|"));
        ScoreProblem problem = Assert.Single(result.Errors);
        Assert.Equal(11, problem.Line);
        Assert.Equal(7, problem.Column);
        Assert.Null(result.Score);
    }

    [Fact]
    public void Validate_CollectsOneProblemPerBadBar_AndKeepsReading()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C16|C48|C32|D10C22|", "Z4|"));
        Assert.Equal([(11, 1), (11, 5), (11, 14)], result.Errors.Select(e => (e.Line, e.Column)));
    }

    [Fact]
    public void Validate_ACrossBarTieLeftOpenByAFailedBar_CausesNoSecondError()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C16D8-E48|E32|", "Z2|"));
        Assert.Single(result.Errors);
    }

    [Fact]
    public void Validate_AFailedBarStillCountsForItsLength_SoTheVoicesStayAligned()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C16|D32|", "Z2|"));
        Assert.Single(result.Errors);
    }

    [Fact]
    public void Validate_AHeaderProblemEndsTheReading()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C16|C16|").Replace("L:1/32", "L:1/3"));
        Assert.Equal((4, 5), (result.Errors[0].Line, result.Errors[0].Column));
        Assert.Single(result.Errors);
    }

    [Fact]
    public void Validate_ALayoutProblemEndsTheReading()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C32||C16|"));
        Assert.Single(result.Errors);
    }

    [Fact]
    public void Validate_ChordInTheInsVoice_IsReportedAtTheChord()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C32|", "\"C\"C32|"));
        ScoreProblem problem = Assert.Single(result.Errors);
        Assert.Equal((13, 1), (problem.Line, problem.Column));
    }

    [Fact]
    public void Validate_UnresolvedTie_IsReportedAtItsNote()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C32-|"));
        Assert.Equal(11, Assert.Single(result.Errors).Line);
    }

    [Fact]
    public void Validate_DifferentMetersInTheTwoVoices_AreReportedOnce()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C32|", extra: "V: Vocal\nM:3/4\nD24|\nV: Ins\nZ|\n"));
        Assert.Single(result.Errors);
    }

    [Fact]
    public void Validate_WarnsOfASectionLabelOutsideTheUsualOnes_AndStaysValid()
    {
        ScoreValidation result = AbcScoreParser.Validate(Score("C32|").Replace("% verse", "% refrain"));
        Assert.True(result.IsValid);
        ScoreProblem warning = Assert.Single(result.Warnings);
        Assert.Equal((9, 3), (warning.Line, warning.Column));
        Assert.Empty(AbcScoreParser.Validate(Score("C32|")).Warnings);
    }

    [Fact]
    public void Lines_CountLikePython_CrlfIsOne_ALoneCrIsOne_VerticalTabIsOne()
    {
        string valid = Score("C32|");
        string bad = Score("C16|");
        Assert.Equal(11, AbcScoreParser.Validate(bad.Replace("\n", "\r\n")).Errors[0].Line);
        Assert.Equal(11, AbcScoreParser.Validate(bad.Replace("\n", "\r")).Errors[0].Line);
        Assert.Equal(11, AbcScoreParser.Validate(bad.Replace("\n", "\v")).Errors[0].Line);
        Assert.True(AbcScoreParser.Validate(valid.Replace("\n", "\r\n")).IsValid);
        Assert.False(AbcScoreParser.Validate(valid + "\n").IsValid);
    }

    [Theory]
    [InlineData("\u001c")]
    [InlineData("\u001d")]
    [InlineData("\u001e")]
    [InlineData("\u0085")]
    [InlineData("\u2028")]
    [InlineData("\u2029")]
    [InlineData("\f")]
    public void Lines_BreakOnEveryPythonLineBreak(string lineBreak)
    {
        string bad = Score("C16|").Replace("\n", lineBreak);
        Assert.Equal(11, AbcScoreParser.Validate(bad).Errors[0].Line);
        Assert.True(AbcScoreParser.Validate(Score("C32|").Replace("\n", lineBreak)).IsValid);
    }

    [Fact]
    public void Compare_RefusesAScoreWithANoteMoreOrLess()
    {
        AbcScore one = AbcScoreParser.Parse(Score("C16D16|"));
        AbcScore two = AbcScoreParser.Parse(Score("C16D8z8|"));
        AbcScore three = AbcScoreParser.Parse(Score("C16D8E8|"));
        Assert.False(AbcScoreComparer.Compare(two, three).Match);
        Assert.False(AbcScoreComparer.Compare(three, two).Match);
        Assert.False(AbcScoreComparer.Compare(one, three).Match);
        Assert.True(AbcScoreComparer.Compare(one, one).Match);
    }

    [Fact]
    public void ABomInFrontOfTheScore_IsRefused_AsTheReferenceDoes()
        => Assert.False(AbcScoreParser.Validate("\ufeff" + Score("C32|")).IsValid);

    [Fact]
    public void Whitespace_IsPythonsWhitespace_NotDotNets()
    {
        Assert.True(AbcScoreParser.Validate(Score("C16\u3000C16|")).IsValid);
        Assert.True(AbcScoreParser.Validate(Score("C16\u00a0C16|")).IsValid);
        Assert.True(AbcScoreParser.Validate(Score("C16\u001fC16|")).IsValid);
    }

    [Fact]
    public void Parse_ThrowsTheFirstProblemOfValidate()
    {
        string text = Score("C16|C48|D10C22|");
        AbcScoreException error = Assert.Throws<AbcScoreException>(() => AbcScoreParser.Parse(text));
        ScoreProblem first = AbcScoreParser.Validate(text).Errors[0];
        Assert.Equal((first.Line, first.Column, first.Message), (error.Line, error.Column, error.Problem));
    }

    [Fact]
    public void NumbersAboveTheTickBound_AreRefused()
    {
        Assert.False(AbcScoreParser.Validate(Score("Z|").Replace("M:4/4", "M:99999999999999999999/4")).IsValid);
        Assert.False(AbcScoreParser.Validate(Score("Z|").Replace("Q:1/4=88", "Q:1/4=" + new string('9', 30))).IsValid);
        Assert.True(AbcScoreParser.Validate(Score("Z|").Replace("M:4/4", "M:999999999/4")).IsValid);
    }

    [Fact]
    public void SharedHelpers_AgreeWithSheetSage2()
    {
        Assert.Equal(ScoreTokenizer.DurationTemplates.TakeWhile(v => v <= 48), AbcDurations.Supported);
        string[] qualities = ["maj", "min", "dim", "aug", "7", "maj7", "min7", "dim7", "hdim7", "sus4", "sus2", "maj6", "min6", "sus4(b7)", "minmaj7"];
        string[] suffixes = [.. qualities.Select(q => AbcPitchSpelling.ChordSymbolToAbc("C:" + q)!.Substring(1))];
        Assert.Equal(AbcChordSymbols.Qualities.OrderBy(q => q, StringComparer.Ordinal), suffixes.OrderBy(q => q, StringComparer.Ordinal));
        foreach (string key in new[] { "C", "G", "Bb", "F#", "Cb", "C#", "Am", "F#m", "Abm", "A#m" })
        {
            Assert.True(AbcKeySignatures.TryGetAccidentals(key, out int[] expected));
            Assert.Equal(expected, AbcPitchSpelling.GetKeyAccidentals(key));
        }
        Assert.Throws<AbcRebuildException>(() => AbcPitchSpelling.GetKeyAccidentals("Cmix"));
        Assert.Equal(AbcVoices.Ids, AbcSerializer.VoiceIds);
    }
}
