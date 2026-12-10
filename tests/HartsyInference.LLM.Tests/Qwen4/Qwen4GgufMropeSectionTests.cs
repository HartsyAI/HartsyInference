using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The qwen4exp GGUF carries the M-RoPE sections as llama.cpp's <c>rope.dimension_sections</c>, padded to four with a zero
/// (<c>[11, 11, 10, 0]</c> over the 35B-A3B's 32 rotary pairs). Without them an image's height and width axes are undefined and the image
/// path refuses.</summary>
public sealed class Qwen4GgufMropeSectionTests
{
    [Fact]
    public void PaddedFourEntryArray_GivesTheThreeSections()
    {
        Assert.Equal([11, 11, 10], Qwen4GgufConfig.MropeSectionOf([11, 11, 10, 0], 32));
    }

    [Fact]
    public void NoArray_IsTextRope()
    {
        Assert.Empty(Qwen4GgufConfig.MropeSectionOf(null, 32));
    }

    [Theory]
    [InlineData(new[] { 11, 11, 10, 4 }, 32)]
    [InlineData(new[] { 11, 11, 10, 0 }, 16)]
    public void SectionsThatDoNotCoverTheRotaryPairs_AreRefused(int[] sections, int pairs)
    {
        Assert.Throws<InvalidDataException>(() => Qwen4GgufConfig.MropeSectionOf(sections, pairs));
    }
}
