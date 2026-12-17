using System.Text.Json;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>The SentencePiece character-map reader, on the map of Cohere's alignment tokenizer (237,561 bytes, sha-256 51d36847…, copied from
/// <c>alignment_tokenizer/tokenizer.json</c> of the pinned checkpoint) and on cases made by the Hugging Face <c>tokenizers</c> library from that file
/// (<c>make_charsmap_cases.py</c>). No model is needed.</summary>
public sealed class SentencePieceCharsMapTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", name);

    private static SentencePieceCharsMap Map() => SentencePieceCharsMap.FromBytes(File.ReadAllBytes(Fixture("alignment_charsmap.bin")));

    [Theory]
    [InlineData("ｆｕｌｌ", "full")]
    [InlineData("①②③", "123")]
    [InlineData("ﬁ", "fi")]
    [InlineData("ｶﾀｶﾅ", "カタカナ")]
    [InlineData("ﷲ", "الله")]
    [InlineData("plain ascii stays", "plain ascii stays")]
    [InlineData("日本語", "日本語")]
    public void Normalize_RewritesCompatibilityCharactersAndKeepsTheRest(string text, string expected) => Assert.Equal(expected, Map().Normalize(text));

    [Fact]
    public void TheWholeNormalizerChain_AgreesWithTheTokenizersLibrary_OnEveryCase()
    {
        SentencePieceCharsMap map = Map();
        using JsonDocument cases = JsonDocument.Parse(File.ReadAllBytes(Fixture("charsmap_cases.json")));
        int count = 0;
        foreach (JsonElement c in cases.RootElement.EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            Assert.Equal(c.GetProperty("normalized").GetString(), CohereAsrAlignmentTokenizer.Normalize(text, map));
            count++;
        }
        Assert.Equal(27, count);
    }

    [Fact]
    public void ABlobShorterThanItsHeader_IsRefused()
    {
        Assert.Throws<InvalidDataException>(() => SentencePieceCharsMap.FromBytes([1, 2]));
        Assert.Throws<InvalidDataException>(() => SentencePieceCharsMap.FromBytes([0xFF, 0xFF, 0, 0, 1, 2, 3, 4]));
        // A blob of four zero bytes names a trie of no units, which has no root.
        Assert.Throws<InvalidDataException>(() => SentencePieceCharsMap.FromBytes([0, 0, 0, 0]));
    }

    [Fact]
    public void AReplacementOffsetPastThePool_IsRefused_NotRead()
    {
        // Cut the pool off the real map: the first key that matches then points past its end.
        byte[] blob = File.ReadAllBytes(Fixture("alignment_charsmap.bin"));
        int trie = (int)BitConverter.ToUInt32(blob, 0);
        SentencePieceCharsMap cut = SentencePieceCharsMap.FromBytes(blob.AsSpan(0, 4 + trie));
        Assert.Throws<InvalidDataException>(() => cut.Normalize("\uFF46\uFF55\uFF4C\uFF4C"));
    }
}
