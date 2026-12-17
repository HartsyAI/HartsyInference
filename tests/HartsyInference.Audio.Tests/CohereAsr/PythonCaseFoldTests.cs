using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Expected values are Python 3.12's <c>str.casefold()</c> (Unicode 15.0), printed from the interpreter.</summary>
public sealed class PythonCaseFoldTests
{
    [Theory]
    [InlineData("Straße", "strasse")]
    [InlineData("ΟΔΥΣΣΕΥΣ", "οδυσσευσ")]
    [InlineData("οδυσσεύς", "οδυσσεύσ")]   // final sigma folds to sigma
    [InlineData("ΐΰ", "ΐΰ")]                                                       // three code points each
    [InlineData("İ", "i̇")]
    [InlineData("ǅ", "ǆ")]
    [InlineData("ﬁ", "fi")]
    [InlineData("Ꭰ", "Ꭰ")]                                                                                           // Cherokee folds to upper case
    [InlineData("ꭰ", "Ꭰ")]
    [InlineData("\U00010400", "\U00010428")]                                                                                   // astral Deseret
    [InlineData("日本語 ABC", "日本語 abc")]
    [InlineData("ẞ", "ss")]
    [InlineData("ΐ", "ΐ")]
    public void Apply_FoldsLikePython(string input, string expected) => Assert.Equal(expected, PythonCaseFold.Apply(input));

    [Fact]
    public void Apply_LeavesFoldedTextAlone() => Assert.Equal("already folded 123", PythonCaseFold.Apply("already folded 123"));

    [Fact]
    public void Apply_IsIdempotent()
    {
        string text = "Straße ΐ İ Ꭰ \U00010400";
        string once = PythonCaseFold.Apply(text);
        Assert.Equal(once, PythonCaseFold.Apply(once));
    }
}
