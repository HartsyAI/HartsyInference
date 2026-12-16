using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>Expected strings are CPython 3.12 <c>str.lower()</c> results.</summary>
public sealed class PythonCaseTests
{
    [Theory]
    [InlineData("Heavy Metal", "heavy metal")]
    [InlineData("İstanbul", "i̇stanbul")]
    [InlineData("ẞ STRASSE", "ß strasse")]
    [InlineData("ＡＢＣ", "ａｂｃ")]
    [InlineData("\U00010400", "\U00010428")]
    [InlineData("", "")]
    public void Lower_MatchesPython(string text, string expected)
    {
        Assert.Equal(expected, PythonCase.Lower(text));
    }

    [Theory]
    [InlineData("ΟΔΥΣΣΕΥΣ", "οδυσσευς")]
    [InlineData("ΣΑΣ.", "σας.")]
    [InlineData("Σ", "σ")]
    [InlineData("ΑΣΑ", "ασα")]
    [InlineData("ΑΣ'", "ας'")]
    public void Lower_UsesFinalSigmaOnlyAtTheEndOfAWord(string text, string expected)
    {
        Assert.Equal(expected, PythonCase.Lower(text));
    }

    [Fact]
    public void Lower_KeepsLoneSurrogatesAndTreatsThemAsUncased()
    {
        // Built in code: a lone surrogate does not survive test-case serialization as inline data.
        string lone = "\ud800";

        Assert.Equal("x" + lone, PythonCase.Lower("X" + lone));
        Assert.Equal("a" + lone + "σ", PythonCase.Lower("A" + lone + "Σ"));
        Assert.Equal("σ" + lone, PythonCase.Lower("Σ" + lone));
        Assert.Equal("xς" + lone, PythonCase.Lower("xΣ" + lone));
    }
}
