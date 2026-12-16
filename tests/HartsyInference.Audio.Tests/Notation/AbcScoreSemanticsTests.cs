using HartsyInference.Audio.Notation;
using Xunit;
using static HartsyInference.Audio.Tests.Notation.AbcScoreText;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>The meaning of the dialect, one named fault per test, with times in ticks of 1/256 quarter note (one quarter is 256).</summary>
public sealed class AbcScoreSemanticsTests
{
    private const int Q = AbcTime.TicksPerQuarter;

    private static int[] Pitches(string text, ScoreVoiceName voice = ScoreVoiceName.Vocal)
        => [.. AbcScoreParser.Parse(text).Voice(voice).Notes.Select(n => n.Pitch)];

    [Fact]
    public void KeyDecidesUnmarkedPitches() => Assert.Equal([66, 61, 65, 65], Pitches(Score("F8C8=F8F8|", key: "D")));

    [Fact]
    public void Accidental_PropagatesAcrossOctaves_UntilTheBarEnds() => Assert.Equal([66, 78, 65, 77], Pitches(Score("^F8f8=F8f8|")));

    [Fact]
    public void Accidental_ResetsAtTheBarline() => Assert.Equal([66, 65], Pitches(Score("^F32|F32|", "Z2|")));

    [Fact]
    public void Tie_AcrossABar_KeepsThePitchOfTheFirstNote_ThenTheBarStateApplies()
    {
        ScoreNote[] notes = [.. AbcScoreParser.Parse(Score("^F32-|F8F24|", "Z2|")).Vocal.Notes];
        Assert.Equal([(0L, 66, 5L * Q), (5L * Q, 65, 3L * Q)], notes.Select(n => (n.Start, n.Pitch, n.Duration)));
    }

    [Fact]
    public void Tie_SplitByAChord_IsOneNote_WithTwoChords()
    {
        AbcScore score = AbcScoreParser.Parse(Score("\"C\"C16-\"Am7\"C16|"));
        Assert.Single(score.Vocal.Notes);
        Assert.Equal(4L * Q, score.Vocal.Notes[0].Duration);
        Assert.Equal([(0L, "C"), (2L * Q, "Am7")], score.Vocal.Chords.Select(c => (c.Time, c.Symbol)));
    }

    [Fact]
    public void DoubleAccidentals_ArePitched() => Assert.Equal([67, 69], Pitches(Score("^^F16__B16|")));

    [Fact]
    public void MinorKey_UsesItsSignature() => Assert.Equal(66, Pitches(Score("F32|", key: "F#m"))[0]);

    [Fact]
    public void InlineKeyChange_ResetsTheAccidentalsAndChangesTheSignature()
    {
        Assert.Equal([65, 66], Pitches(Score("F16[K:D]F16|", "z16[K:D]z16|")));
        Assert.Equal([66, 65], Pitches(Score("^F16[K:C]F16|", "z16[K:C]z16|")));
    }

    [Fact]
    public void CompoundMeter_HasItsOwnBarLength()
        => Assert.Equal(3L * Q, AbcScoreParser.Parse(Score("C8D8E8|", meter: "6/8")).DurationTicks);

    [Fact]
    public void MeterChange_StartsANewGroupWithItsOwnLength()
        => Assert.Equal(7L * Q, AbcScoreParser.Parse(Score("C32|", extra: "V: Vocal\nM:3/4\nD24|\nV: Ins\nM:3/4\nZ|\n")).DurationTicks);

    [Fact]
    public void CompressedRests_ExpandToBars() => Assert.Equal(4, AbcScoreParser.Parse(Score("Z4|", "Z4|")).Vocal.Bars.Count);

    [Fact]
    public void Rearticulation_IsNotATie_AndATieIsNotARearticulation()
    {
        Assert.Single(AbcScoreParser.Parse(Score("C16-C16|")).Vocal.Notes);
        Assert.Equal(2, AbcScoreParser.Parse(Score("C16C16|")).Vocal.Notes.Count);
    }

    [Fact]
    public void LeadingZerosInALength_AreTheSameLength() => Assert.Equal(4L * Q, AbcScoreParser.Parse(Score("C032|")).Vocal.Notes[0].Duration);

    [Fact]
    public void Time_IsCountedInExactTicks_ForTheFinestGrid()
    {
        string text = Score("C1z1|", meter: "2/1024").Replace("L:1/32", "L:1/1024");
        AbcScore score = AbcScoreParser.Parse(text);
        Assert.Equal(2, score.DurationTicks);
        Assert.Equal("1/128", score.DurationQuarters);
        Assert.Equal(1, score.Vocal.Notes[0].Duration);
    }

    [Theory]
    [InlineData("C16|")]
    [InlineData("C48|")]
    [InlineData("C32-|")]
    [InlineData("C10C22|")]
    [InlineData("C32||")]
    [InlineData("C32\"C\"|")]
    [InlineData("Z5|")]
    public void BadBar_IsRefused_WithItsPlace(string vocal)
    {
        AbcScoreException error = Assert.Throws<AbcScoreException>(() => AbcScoreParser.Parse(Score(vocal)));
        Assert.True(error.Line >= 1 && error.Column >= 1);
    }

    [Fact]
    public void StripChords_KeepsEveryOtherByte_IncludingLineEndings()
    {
        string text = Score("\"C\"C32|").Replace("\n", "\r\n");
        Assert.Equal(text.Replace("\"C\"", ""), AbcChordStripper.Strip(text));
    }

    [Fact]
    public void StripChords_KeepingOneVoice_SilencesTheOtherWithRests()
    {
        AbcScore score = AbcScoreParser.Parse(AbcChordStripper.Strip(Score("\"C\"C32|", "E32|"), ScoreVoiceName.Ins));
        Assert.Empty(score.Vocal.Notes);
        Assert.Single(score.Ins.Notes);
    }

    [Fact]
    public void Compare_TellsRearticulationFromATie_AndOnsetShifts()
    {
        AbcScore whole = AbcScoreParser.Parse(Score("C32|"));
        Assert.True(AbcScoreComparer.Compare(whole, AbcScoreParser.Parse(Score("C16-C16|"))).Match);
        Assert.False(AbcScoreComparer.Compare(whole, AbcScoreParser.Parse(Score("C16C16|"))).Match);
        Assert.False(AbcScoreComparer.Compare(AbcScoreParser.Parse(Score("C16z16|")), AbcScoreParser.Parse(Score("z16C16|"))).Match);
    }

    [Fact]
    public void Compare_TempoChange_NeedsPermission()
    {
        AbcScore a = AbcScoreParser.Parse(Score("C32|"));
        AbcScore b = AbcScoreParser.Parse(Score("C32|").Replace("=88", "=80"));
        Assert.False(AbcScoreComparer.Compare(a, b).Match);
        Assert.True(AbcScoreComparer.Compare(a, b, null, allowTempoChange: true).Match);
    }

    [Fact]
    public void Compare_NamesTheFirstDifferingNote_ItsBarAndItsLine()
    {
        AbcScore a = AbcScoreParser.Parse(Score("C32|D32|", "Z2|"));
        AbcScore b = AbcScoreParser.Parse(Score("C32|E32|", "Z2|"));
        ScoreDifference difference = Assert.Single(AbcScoreComparer.Compare(a, b).Differences);
        Assert.Equal(2, difference.NoteIndex);
        Assert.Equal(2, difference.BeforeBar);
        Assert.Equal(2, difference.AfterBar);
        Assert.Equal(11, difference.Before!.Value.Range.Line);
    }

    [Fact]
    public void Instrumental_VocalWinsAnOverlap_AndNamesWhatItCut()
    {
        InstrumentalResult result = AbcInstrumentalizer.Convert(Score("z8C16z8|", "G32|").Replace("Q:1/4=88", "Q:1/4=96"));
        ChangedInsNote cut = Assert.Single(result.Changed);
        Assert.Equal([new ScoreSpan(0, 1L * Q), new ScoreSpan(3L * Q, 1L * Q)], cut.Retained);
        Assert.Equal([67, 60, 67], AbcScoreParser.Parse(result.Text).Ins.Notes.Select(n => n.Pitch));
    }

    [Fact]
    public void Instrumental_ErrorPolicy_RefusesAnOverlap()
        => Assert.Throws<InvalidOperationException>(() => AbcInstrumentalizer.Convert(Score("C32|", "E32|"), OverlapPolicy.Error));

    [Fact]
    public void Instrumental_RefusesAnInlineKeyChangeInsideABar()
        => Assert.Throws<InvalidOperationException>(() => AbcInstrumentalizer.Convert(Score("C8[K:G]F24|", "z8[K:G]z24|")));

    [Fact]
    public void Instrumental_KeepsAnUnknownSectionLabelAsWritten()
    {
        InstrumentalResult result = AbcInstrumentalizer.Convert(Score("C32|").Replace("% verse", "% refrain"));
        Assert.Contains("\n% refrain\n", result.Text);
    }

    [Fact]
    public void Instrumental_RecomputesTheUnitFrom32_AndRefusesMeterDenominators512AndUp()
    {
        InstrumentalResult result = AbcInstrumentalizer.Convert(Score("C16|").Replace("L:1/32", "L:1/16"));
        Assert.Contains("\nL:1/32\n", result.Text);
        string fine = Score("C1|", meter: "1/512").Replace("L:1/32", "L:1/512");
        Assert.True(AbcScoreParser.Validate(fine).IsValid);
        Assert.Throws<InvalidOperationException>(() => AbcInstrumentalizer.Convert(fine));
    }

    [Fact]
    public void Instrumental_WithoutChords_WritesAVocalVoiceOfRestsOnly()
    {
        InstrumentalResult result = AbcInstrumentalizer.Convert(Score("\"C\"C8\"G7\"D8z16|"), keepChords: false);
        Assert.Empty(AbcScoreParser.Parse(result.Text).Vocal.Chords);
    }

    [Fact]
    public void Instrumental_SpellsNotesLikeTheReference_NeverWithDoubleAccidentals()
    {
        foreach (string key in new[] { "C", "Bm", "Db", "C#", "Cb", "F#m" })
        {
            List<ScoreNote> notes = [.. Enumerable.Range(0, 128).Select(p => new ScoreNote(p * Q, p, Q, default))];
            string written = AbcScoreWriter.Write(80, Enumerable.Repeat(new ScoreBarSpec(4, 4, key), 32).ToList(), notes, []);
            Assert.DoesNotContain("^^", written);
            Assert.DoesNotContain("__", written);
            Assert.Equal(Enumerable.Range(0, 128), AbcScoreParser.Parse(written).Ins.Notes.Select(n => n.Pitch));
        }
    }

    [Fact]
    public void Writer_GroupsFourBarsAtATime_AndCompressesIdleBars()
    {
        string written = AbcScoreWriter.Write(81, Enumerable.Repeat(new ScoreBarSpec(4, 4, "C"), 5).ToList(), [new ScoreNote(16L * Q, 60, 4L * Q, default)], []);
        Assert.Contains("Z4|", written);
        Assert.Equal(5, AbcScoreParser.Parse(written).Ins.Bars.Count);
    }

    [Fact]
    public void Writer_SplitsAnUnsupportedLength_IntoTiedSupportedOnes()
    {
        string written = AbcScoreWriter.Write(80, [new ScoreBarSpec(4, 4, "C")], [new ScoreNote(0, 60, 5L * Q / 4, default)], []);
        Assert.DoesNotContain("C10", written);
        Assert.Equal(5L * Q / 4, AbcScoreParser.Parse(written).Ins.Notes[0].Duration);
    }

    [Fact]
    public void DurationSplit_EqualsTheGreedyDescendingSplit_ForEveryLengthUpTo400()
    {
        for (int units = 1; units <= 400; units++)
        {
            List<int> parts = [];
            Assert.True(AbcDurations.TrySplit(units, parts));
            int left = units;
            List<int> expected = [];
            foreach (int part in AbcDurations.Supported.Reverse())
            {
                while (left >= part)
                {
                    expected.Add(part);
                    left -= part;
                }
            }
            Assert.Equal(expected, parts);
            Assert.Equal(units, parts.Sum());
        }
    }
}
