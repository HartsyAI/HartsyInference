using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>Added tokens that a <c>tokenizer.json</c> marks <c>"special": false</c> (the SVG model's <c>&lt;svg</c> and <c>&lt;path</c>): Hugging Face finds them in the
/// raw text when encoding and prints them when decoding. Without <c>plainAddedTokensAreText</c> every added token stays control, as before.</summary>
public sealed class PlainAddedTokenTests
{
    private const int Svg = 256, Xmlns = 257, End = 258, Ab = 259;

    private static Stream TokenizerJson()
    {
        Dictionary<string, int> vocab = [];
        for (int b = 0; b < 256; b++) vocab[ByteLevelCodec.EncodeBytes([(byte)b])] = b;
        vocab["<svg"] = Svg;
        vocab[" xmlns=\""] = Xmlns;     // a vocabulary may hold an added token as raw text, spaces and all
        vocab["<|end|>"] = End;
        vocab["ab"] = Ab;
        var json = new
        {
            added_tokens = new object[]
            {
                new { id = Svg, content = "<svg", special = false, normalized = false },
                new { id = Xmlns, content = " xmlns=\"", special = false, normalized = false },
                new { id = End, content = "<|end|>", special = true, normalized = false },
            },
            model = new { type = "BPE", vocab, merges = new[] { "a b" } },
        };
        return new MemoryStream(JsonSerializer.SerializeToUtf8Bytes(json));
    }

    [Fact]
    public void ByDefaultEveryAddedTokenIsControl_AndTheTextIsSplitIntoBytes()
    {
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(TokenizerJson());
        // The byte-level alphabet maps a space to a different id than its byte value, so compare through the codec rather than raw bytes.
        Assert.DoesNotContain(Svg, tokenizer.Encode("<svg", addSpecial: false));
        Assert.Equal(string.Empty, tokenizer.Decode([Svg, Xmlns]));
    }

    [Fact]
    public void WithTheFlagPlainAddedTokensAreFoundInTheText_AndDecodeAsText()
    {
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(TokenizerJson(), plainAddedTokensAreText: true);
        int x = tokenizer.Encode("x", addSpecial: false)[0];
        Assert.Equal([Svg, Xmlns, x], tokenizer.Encode("<svg xmlns=\"x", addSpecial: false));
        Assert.Equal([Svg, Xmlns, x], tokenizer.Encode("<svg xmlns=\"x", addSpecial: true));
        Assert.Equal([Ab, Svg], tokenizer.Encode("ab<svg", addSpecial: false));
        Assert.Equal("<svg xmlns=\"x", tokenizer.Decode([Svg, Xmlns, x]));
        // A special added token is still control: decoded as nothing, found in text only when special tokens are added.
        Assert.Equal("<svg", tokenizer.Decode([Svg, End]));
        Assert.Equal([End], tokenizer.Encode("<|end|>", addSpecial: true));
        Assert.DoesNotContain(End, tokenizer.Encode("<|end|>", addSpecial: false));
    }

    [Theory]
    [InlineData("lstrip")]
    [InlineData("rstrip")]
    [InlineData("single_word")]
    public void WithTheFlagATokenThatStripsOrMatchesWholeWordsIsRefused(string property)
    {
        Dictionary<string, int> vocab = [];
        for (int b = 0; b < 256; b++) vocab[ByteLevelCodec.EncodeBytes([(byte)b])] = b;
        vocab["<svg"] = Svg;
        Dictionary<string, object> token = new() { ["id"] = Svg, ["content"] = "<svg", ["special"] = false, [property] = true };
        var json = new { added_tokens = new object[] { token }, model = new { type = "BPE", vocab, merges = Array.Empty<string>() } };
        using MemoryStream stream = new(JsonSerializer.SerializeToUtf8Bytes(json));

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => HfTokenizerJson.LoadByteLevelBpe(stream, plainAddedTokensAreText: true));
        Assert.Contains(property, error.Message);
    }

    private static Stream MarkerTokenizerJson()
    {
        Dictionary<string, int> vocab = [];
        for (int b = 0; b < 256; b++) vocab[ByteLevelCodec.EncodeBytes([(byte)b])] = b;
        vocab["<svg"] = Svg;
        vocab["<\uFF5CUser\uFF5C>"] = Xmlns;
        vocab["ab"] = Ab;
        var json = new
        {
            added_tokens = new object[]
            {
                new { id = Svg, content = "<svg", special = false, normalized = false },
                new { id = Xmlns, content = "<\uFF5CUser\uFF5C>", special = false, normalized = false },
            },
            model = new { type = "BPE", vocab, merges = new[] { "a b" } },
        };
        return new MemoryStream(JsonSerializer.SerializeToUtf8Bytes(json));
    }

    private static readonly int[] MarkerBytes = [60, 239, 189, 156, 85, 115, 101, 114, 239, 189, 156, 62];

    /// <summary>Every tokenizer but the Unlimited-SVG one is opened without the flag: its ids, its special literals and what the chat escaper sees are
    /// exactly what they were (the <c>literals</c> argument is null, so no marker table exists and <c>SpecialLiterals</c> is the special set itself).</summary>
    [Fact]
    public void WithoutTheFlagTheIdsAndTheSpecialLiteralsAreWhatTheyWereBefore_MarkerShapedTokensIncluded()
    {
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(MarkerTokenizerJson());
        // Both added tokens are control tokens here, as they always were: listed, found only when special tokens are added, skipped on decode.
        Assert.Equal(["<\uFF5CUser\uFF5C>", "<svg"], tokenizer.SpecialLiterals.OrderByDescending(l => l.Length).ToArray());
        Assert.Equal(Xmlns, tokenizer.SpecialId("<\uFF5CUser\uFF5C>"));
        Assert.Equal(Svg, tokenizer.SpecialId("<svg"));
        Assert.Equal([104, 105, Xmlns, 120], tokenizer.Encode("hi<\uFF5CUser\uFF5C>x", addSpecial: true));
        Assert.Equal([104, 105, .. MarkerBytes, 120], tokenizer.Encode("hi<\uFF5CUser\uFF5C>x", addSpecial: false));
        Assert.Equal([Ab, Svg], tokenizer.Encode("ab<svg", addSpecial: true));
        Assert.Equal(string.Empty, tokenizer.Decode([Xmlns, Svg]));
    }

    /// <summary>With the flag only the marker-shaped token changes: it stays text to the decoder, is not found in raw text, and is named to the
    /// escaper; the SVG vocabulary token is found in the text as before.</summary>
    [Fact]
    public void WithTheFlagOnlyTheMarkerShapedTokenChangesHowItIsFound()
    {
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(MarkerTokenizerJson(), plainAddedTokensAreText: true);
        Assert.Contains("<\uFF5CUser\uFF5C>", tokenizer.SpecialLiterals);
        Assert.Equal(Xmlns, tokenizer.SpecialId("<\uFF5CUser\uFF5C>"));
        Assert.Equal([104, 105, .. MarkerBytes, 120], tokenizer.Encode("hi<\uFF5CUser\uFF5C>x", addSpecial: true));
        Assert.Equal([104, 105, .. MarkerBytes, 120], tokenizer.Encode("hi<\uFF5CUser\uFF5C>x", addSpecial: false));
        Assert.Equal([Ab, Svg], tokenizer.Encode("ab<svg", addSpecial: false));
        Assert.Equal("<\uFF5CUser\uFF5C><svg", tokenizer.Decode([Xmlns, Svg]));
    }
}
