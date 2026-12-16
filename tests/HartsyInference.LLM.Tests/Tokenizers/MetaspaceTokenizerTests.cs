using System.Text.Json.Nodes;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.Tokenizers;

/// <summary>A byte-fallback BPE <c>tokenizer.json</c> with a Metaspace pre-tokenizer and no normalizer (Nanbeige): the leading <c>▁</c> goes on the first piece of a whole prompt only, never doubles up on a text
/// that starts with a space, and the decoder strips the space it made. Other pre-tokenizers are still refused by name.</summary>
public sealed class MetaspaceTokenizerTests
{
    private const int A = 258, B = 259, SpaceA = 260, SpaceB = 261, Start = 262;

    private static string Json(string scheme, string preTokenizerType = "Metaspace")
    {
        JsonObject vocab = new() { ["<unk>"] = 0 };
        for (int b = 0; b < 256; b++) vocab[$"<0x{b:X2}>"] = b + 1;
        vocab["▁"] = 257; vocab["a"] = A; vocab["b"] = B; vocab["▁a"] = SpaceA; vocab["▁b"] = SpaceB;
        JsonObject root = new()
        {
            ["added_tokens"] = new JsonArray(new JsonObject { ["id"] = Start, ["content"] = "<s>", ["special"] = true, ["normalized"] = false }),
            ["normalizer"] = null,
            ["pre_tokenizer"] = new JsonObject { ["type"] = preTokenizerType, ["replacement"] = "▁", ["prepend_scheme"] = scheme, ["split"] = false },
            ["model"] = new JsonObject
            {
                ["type"] = "BPE", ["unk_token"] = "<unk>", ["byte_fallback"] = true, ["vocab"] = vocab,
                ["merges"] = new JsonArray("▁ a", "▁ b"),
            },
        };
        vocab["<s>"] = Start;
        return root.ToJsonString();
    }

    private static SentencePieceBpeTokenizer Load(string scheme) =>
        SentencePieceBpeTokenizer.FromTokenizerJson(System.Text.Encoding.UTF8.GetBytes(Json(scheme)), new SentencePieceBpeOptions());

    [Fact]
    public void First_PrefixesAWholePromptOnce_AndNotAPieceOfOne()
    {
        SentencePieceBpeTokenizer t = Load("first");

        Assert.Equal([SpaceA, B], t.Encode("ab"));
        Assert.Equal([A, B], t.EncodeOrdinary("ab"));
    }

    [Fact]
    public void First_DoesNotPrefixTheTextAfterASpecialToken()
    {
        SentencePieceBpeTokenizer t = Load("first");

        Assert.Equal([Start, A, B], t.Encode("<s>ab"));
    }

    [Fact]
    public void First_DoesNotDoubleThePrefixOfATextThatStartsWithASpace()
    {
        SentencePieceBpeTokenizer t = Load("first");

        Assert.Equal([SpaceA, B], t.Encode(" ab"));
    }

    [Fact]
    public void Always_PrefixesEveryOrdinaryPiece()
    {
        SentencePieceBpeTokenizer t = Load("always");

        Assert.Equal([SpaceA, B], t.EncodeOrdinary("ab"));
        Assert.Equal([Start, SpaceA, B], t.Encode("<s>ab"));
    }

    [Fact]
    public void Decode_StripsTheSpaceThePrefixMade()
    {
        SentencePieceBpeTokenizer t = Load("first");

        Assert.Equal("ab", t.Decode([SpaceA, B]));
        Assert.Equal("b a", t.Decode([B, SpaceA]));
        Assert.Equal("b", t.Decode([SpaceB]));
    }

    [Fact]
    public void ANeverScheme_AndAnotherPreTokenizer_AreRefusedByName()
    {
        NotSupportedException never = Assert.Throws<NotSupportedException>(() => Load("never"));
        Assert.Contains("never", never.Message, StringComparison.Ordinal);
        NotSupportedException other = Assert.Throws<NotSupportedException>(() =>
            SentencePieceBpeTokenizer.FromTokenizerJson(System.Text.Encoding.UTF8.GetBytes(Json("first", "ByteLevel")), new SentencePieceBpeOptions()));
        Assert.NotNull(other.Message);
    }
}
