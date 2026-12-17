using System.Text;
using HartsyInference.Audio.Text;
using Xunit;

namespace HartsyInference.Audio.Tests.Text;

/// <summary>The shared script rules the speech models and the transcript joiner use, with no model.</summary>
public sealed class WritingScriptsTests
{
    [Theory]
    [InlineData(0x4E00, true)]      // 一
    [InlineData(0x9FFF, true)]
    [InlineData(0x3400, true)]      // extension A
    [InlineData(0x20000, true)]     // extension B
    [InlineData(0xF900, true)]      // compatibility ideograph
    [InlineData(0x3042, false)]     // hiragana
    [InlineData(0x2F800, false)]    // the supplement is Chinese-or-Japanese but not in the Han ranges the other models use
    [InlineData('a', false)]
    public void IsHan_CoversTheIdeographBlocks_AndNotKanaOrLatin(int code, bool expected) => Assert.Equal(expected, WritingScripts.IsHan(code));

    [Theory]
    [InlineData(0x3042, true)]      // hiragana
    [InlineData(0x30A2, true)]      // katakana
    [InlineData(0x31F0, true)]      // katakana phonetic extension
    [InlineData(0xFF71, true)]      // half-width katakana
    [InlineData(0x2F800, true)]
    [InlineData(0x4E2D, true)]
    [InlineData(0x0E01, false)]     // Thai: written without spaces, but neither Chinese nor Japanese
    [InlineData('é', false)]
    public void IsChineseOrJapaneseCharacter_AddsKanaAndTheSupplementToHan(int code, bool expected) =>
        Assert.Equal(expected, WritingScripts.IsChineseOrJapaneseCharacter(code));

    [Theory]
    [InlineData("ja", true)]
    [InlineData("ja-JP", true)]
    [InlineData(" ZH ", true)]
    [InlineData("zh-Hant", true)]
    [InlineData("en", false)]
    [InlineData("th", false)]
    [InlineData("", false)]
    public void IsNoSpaceLanguage_NamesChineseAndJapanese(string language, bool expected) => Assert.Equal(expected, WritingScripts.IsNoSpaceLanguage(language));

    [Fact]
    public void IsChineseOrJapanese_NeedsMoreThanHalfOfTheLettersToBeHanOrKana()
    {
        Assert.True(WritingScripts.IsChineseOrJapanese("ロスB数が小さいほど、"));
        Assert.True(WritingScripts.IsChineseOrJapanese("今天天气很好"));
        Assert.False(WritingScripts.IsChineseOrJapanese("Hello 世界 and more words"));
        Assert.False(WritingScripts.IsChineseOrJapanese("لا تجعل القماش"));
        Assert.False(WritingScripts.IsChineseOrJapanese(string.Empty));
        Assert.False(WritingScripts.IsChineseOrJapanese("1234 、。"));
        // Half and half is not "more than half".
        Assert.False(WritingScripts.IsChineseOrJapanese("日本 ab"));
    }

    [Fact]
    public void WritesWithoutSpaces_HoldsForCjkAndSoutheastAsianScripts_AndTheJoinerUsesTheSameRule()
    {
        foreach (int code in new[] { 0x4E2D, 0x3042, 0x30A2, 0xFF71, 0x3001, 0x0E01, 0x0E81, 0x1000, 0x1780 })
        {
            Rune rune = new(code);
            Assert.True(WritingScripts.WritesWithoutSpaces(rune), $"U+{code:X4}");
            Assert.True(TranscriptJoiner.WritesWithoutSpaces(rune), $"U+{code:X4}");
        }
        foreach (int code in new[] { 'a', 'é', 0x0627, 0x0410, 0xAC00 })
        {
            Rune rune = new(code);
            Assert.False(WritingScripts.WritesWithoutSpaces(rune), $"U+{code:X4}");
            Assert.False(TranscriptJoiner.WritesWithoutSpaces(rune), $"U+{code:X4}");
        }
    }
}
