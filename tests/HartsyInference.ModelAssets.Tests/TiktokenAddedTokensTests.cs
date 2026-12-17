using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The one <c>added_tokens_decoder</c> parser every tiktoken-based family reads <c>tokenizer_config.json</c> with: good tables read, a malformed entry throws and is never skipped.</summary>
public sealed class TiktokenAddedTokensTests
{
    private const string Source = "tokenizer_config.json";

    [Fact]
    public void ReadAddedTokens_GivesIdLiteralAndSpecialFlag()
    {
        IReadOnlyDictionary<int, (string Content, bool Special)> table = TiktokenFileTokenizer.ReadAddedTokens(
            """{"added_tokens_decoder":{"7":{"content":"<a>","special":true},"9":{"content":"b"}}}""", Source, required: true);

        Assert.Equal(2, table.Count);
        Assert.Equal(("<a>", true), table[7]);
        Assert.Equal(("b", false), table[9]);
    }

    [Fact]
    public void ReadAddedTokens_WithoutTheTable_IsEmptyWhenOptional_AndAnErrorWhenRequired()
    {
        Assert.Empty(TiktokenFileTokenizer.ReadAddedTokens("{}", Source, required: false));
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => TiktokenFileTokenizer.ReadAddedTokens("{}", Source, required: true));
        Assert.Contains("added_tokens_decoder", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("""{"added_tokens_decoder":{"x":{"content":"<a>"}}}""", "non-integer added token id 'x'")]
    [InlineData("""{"added_tokens_decoder":{"-3":{"content":"<a>"}}}""", "non-integer added token id '-3'")]
    [InlineData("""{"added_tokens_decoder":{"3":{"special":true}}}""", "added token 3 no string content")]
    [InlineData("""{"added_tokens_decoder":{"3":{"content":5}}}""", "added token 3 no string content")]
    [InlineData("""{"added_tokens_decoder":{"3":"<a>"}}""", "added token 3 no string content")]
    [InlineData("""{"added_tokens_decoder":[]}""", "not an object")]
    [InlineData("""{"added_tokens_decoder":""", "not valid JSON")]
    public void ReadAddedTokens_MalformedEntry_Throws(string json, string expected)
    {
        foreach (bool required in new[] { true, false })
        {
            InvalidDataException ex = Assert.Throws<InvalidDataException>(() => TiktokenFileTokenizer.ReadAddedTokens(json, Source, required));
            Assert.Contains(expected, ex.Message, StringComparison.Ordinal);
            Assert.Contains(Source, ex.Message, StringComparison.Ordinal);
        }
    }
}
