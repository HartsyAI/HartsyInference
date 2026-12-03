using System.Text.RegularExpressions;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Generation;

/// <summary>The <c>tokenizer.ggml.pre</c> name of a Qwen3.5-family GGUF (<c>qwen35</c>, written by the SenseNova-Loop-9B files) must select the Qwen2 split
/// regex that the checkpoint's own <c>tokenizer.json</c> uses. Found on the real file: unmapped, a paragraph break after a full stop was two
/// <c>\n</c> pre-tokens where the reference has one.</summary>
public sealed class GgufPreTokenizerNameTests
{
    [Theory]
    [InlineData("qwen2", "Qwen2", GgufTokenizer.Qwen2PreTokenRegex)]
    [InlineData("qwen35", "Qwen35", GgufTokenizer.Qwen35PreTokenRegex)]
    public void QwenNames_SelectTheirOwnRegex(string pre, string family, string regex)
    {
        Assert.Equal(family, GgufLanguageModel.PreTokenizerFamilyFor(pre).ToString());
        Assert.Equal(regex, GgufLanguageModel.PreTokenRegexFor(pre));
    }

    [Fact]
    public void Qwen35Regex_KeepsAParagraphBreakAsOnePreToken()
    {
        string[] pieces = Regex.Matches("planet.\n\nExplain 27.3", GgufTokenizer.Qwen35PreTokenRegex).Select(m => m.Value).ToArray();
        Assert.Equal(["planet", ".\n\n", "Explain", " ", "2", "7", ".", "3"], pieces);
    }

    [Fact]
    public void Nfc_LeavesTextThatIsNotValidUnicodeAlone()
    {
        GgufTokenizer tokenizer = new(["a", "b", "ab"], ["a b"], null, null, null, preTokenizerRegex: GgufTokenizer.Qwen35PreTokenRegex, normalizeNfc: true);
        string loneSurrogate = new((char)0xD83D, 1);   // invalid UTF-16 on its own: string.Normalize throws on it, encoding must not
        Assert.Throws<ArgumentException>(() => loneSurrogate.Normalize(System.Text.NormalizationForm.FormC));
        _ = tokenizer.EncodeOrdinary("ab" + loneSurrogate);
    }

    [Fact]
    public void Qwen35Regex_KeepsCombiningMarksWithTheirWord_WhereQwen2DoesNot()
    {
        const string hindi = "हिन्दी";   // Devanagari letters and vowel signs
        Assert.Equal([hindi], Regex.Matches(hindi, GgufTokenizer.Qwen35PreTokenRegex).Select(m => m.Value).ToArray());
        Assert.True(Regex.Matches(hindi, GgufTokenizer.Qwen2PreTokenRegex).Count > 1);
    }
}
