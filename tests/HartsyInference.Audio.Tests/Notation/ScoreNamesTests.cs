using HartsyInference.Audio.Notation;
using Xunit;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>The one strict reading of option words that the CLI and the API share.</summary>
public sealed class ScoreNamesTests
{
    [Theory]
    [InlineData("vocal", ScoreVoiceName.Vocal)]
    [InlineData("Vocal", ScoreVoiceName.Vocal)]
    [InlineData("INS", ScoreVoiceName.Ins)]
    [InlineData("ins", ScoreVoiceName.Ins)]
    public void Voice_ReadsTheTwoNames(string text, ScoreVoiceName expected)
    {
        Assert.True(ScoreNames.TryVoice(text, out ScoreVoiceName voice));
        Assert.Equal(expected, voice);
    }

    [Theory]
    [InlineData("0")]
    [InlineData("1")]
    [InlineData("vocal,ins")]
    [InlineData(" vocal")]
    [InlineData("")]
    [InlineData(null)]
    [InlineData("bass")]
    public void Voice_RefusesAnythingElse(string? text) => Assert.False(ScoreNames.TryVoice(text, out _));

    [Theory]
    [InlineData("vocal", OverlapPolicy.Vocal)]
    [InlineData("ERROR", OverlapPolicy.Error)]
    public void Overlap_ReadsTheTwoNames(string text, OverlapPolicy expected)
    {
        Assert.True(ScoreNames.TryOverlap(text, out OverlapPolicy overlap));
        Assert.Equal(expected, overlap);
    }

    [Theory]
    [InlineData("0")]
    [InlineData("1")]
    [InlineData("vocal,error")]
    [InlineData("ins")]
    [InlineData(null)]
    public void Overlap_RefusesAnythingElse(string? text) => Assert.False(ScoreNames.TryOverlap(text, out _));
}
