using HartsyInference.Audio.Text;
using Xunit;

namespace HartsyInference.Audio.Tests.Text;

/// <summary>The one rule that joins transcript pieces: a space between pieces unless the join sits in a script written without word spaces.</summary>
public sealed class TranscriptJoinerTests
{
    [Theory]
    [InlineData("Hello there", "general Kenobi", "Hello there general Kenobi")]            // English keeps its space
    [InlineData("Bonjour le monde.", "Il fait beau.", "Bonjour le monde. Il fait beau.")]
    [InlineData("Привет мир.", "Как дела?", "Привет мир. Как дела?")]
    [InlineData("Γειά σου", "κόσμε", "Γειά σου κόσμε")]
    [InlineData("مرحبا بالعالم", "كيف حالك", "مرحبا بالعالم كيف حالك")]
    [InlineData("안녕하세요 여러분", "반갑습니다", "안녕하세요 여러분 반갑습니다")]               // Hangul spaces its words
    [InlineData("Xin chào các bạn", "Hôm nay trời đẹp", "Xin chào các bạn Hôm nay trời đẹp")]
    [InlineData("今日は天気が", "いいですね", "今日は天気がいいですね")]                      // Japanese
    [InlineData("今天天气", "很好。", "今天天气很好。")]                                     // Chinese
    [InlineData("これはテスト。", "次の文です。", "これはテスト。次の文です。")]                // ideographic stop at the join
    [InlineData("สวัสดีครับ", "ยินดีที่ได้รู้จัก", "สวัสดีครับยินดีที่ได้รู้จัก")]                // Thai
    [InlineData("ສະບາຍດີ", "ທຸກຄົນ", "ສະບາຍດີທຸກຄົນ")]                                   // Lao
    [InlineData("សួស្តី", "អ្នកទាំងអស់គ្នា", "សួស្តីអ្នកទាំងអស់គ្នា")]                         // Khmer
    [InlineData("မင်္ဂလာပါ", "ခင်ဗျား", "မင်္ဂလာပါခင်ဗျား")]                                  // Myanmar
    public void JoinsByTheScriptAtTheBoundary(string first, string second, string expected) =>
        Assert.Equal(expected, TranscriptJoiner.Join([first, second]));

    [Fact]
    public void ASwitchOfScript_KeepsTheSpaceTheOldJoinGave()
    {
        // the space goes only between two pieces of a no-space script; a Latin piece next to Japanese keeps it, as before the rule
        Assert.Equal("会議は Zoom で行います", TranscriptJoiner.Join(["会議は", "Zoom", "で行います"]));
        Assert.Equal("テスト test", TranscriptJoiner.Join(["テスト", "test"]));
        Assert.Equal("日本語。 Next", TranscriptJoiner.Join(["日本語。", "Next"]));
    }

    [Fact]
    public void WhiteSpaceAndEmptyPieces_AreDropped()
    {
        Assert.Equal("a b c", TranscriptJoiner.Join(["  a ", "", "   ", "b\n", "\tc"]));
        Assert.Equal(string.Empty, TranscriptJoiner.Join([]));
        Assert.Equal(string.Empty, TranscriptJoiner.Join(["", " "]));
    }

    [Fact]
    public void ASurrogatePairAtTheJoin_IsReadAsOneCharacter()
    {
        // U+20BB7 (a CJK extension B ideograph, one character of two UTF-16 units) is read whole at the join.
        Assert.Equal("\U00020BB7 next", TranscriptJoiner.Join(["\U00020BB7", "next"]));
        Assert.Equal("\U00020BB7\U00020BB7", TranscriptJoiner.Join(["\U00020BB7", "\U00020BB7"]));
        Assert.Equal("a \U0001F600", TranscriptJoiner.Join(["a", "\U0001F600"]));
    }
}
