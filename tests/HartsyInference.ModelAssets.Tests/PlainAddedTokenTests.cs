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
}
