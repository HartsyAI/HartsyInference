using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;
using Microsoft.ML.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>The embedded umT5 SentencePiece model against upstream sentencepiece 0.2.3 (EncodeAsIds), from
/// <c>Fixtures/SentencePiece/umt5_ids.json</c>, made by <c>tools/tokenizers/dump_sentencepiece_ids.py</c>. Its byte
/// pieces start at id 17, so the ids Microsoft.ML.Tokenizers gives for byte-fallback characters are wrong.</summary>
public sealed class T5TokenizerByteFallbackTests
{
    private const string Model = "umt5";

    [Fact]
    public void Umt5_MatchesUpstreamSentencePieceOnEveryPrompt()
    {
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5();
        foreach (Case c in Cases())
        {
            Assert.True(c.Ids.SequenceEqual(tokenizer.EncodeRaw(c.Prompt)), $"ids differ for {Show(c.Prompt)}");
        }
    }

    [Fact]
    public void Umt5_PromptsWithoutByteFallbackKeepTheLibraryIds()
    {
        SentencePieceTokenizer library = Library();
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5();
        int checkedPrompts = 0;
        foreach (Case c in Cases().Where(c => !c.ByteFallback))
        {
            Assert.Equal(library.EncodeToIds(c.Prompt), tokenizer.EncodeRaw(c.Prompt));
            checkedPrompts++;
        }
        Assert.Equal(19, checkedPrompts);
    }

    [Fact]
    public void Umt5_ByteFallbackPromptsDifferFromTheLibraryOnlyInByteIds()
    {
        SentencePieceTokenizer library = Library();
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5();
        int first = Fixture().GetProperty("first_byte_piece").GetInt32();
        int fallbackPrompts = 0;
        foreach (Case c in Cases().Where(c => c.ByteFallback))
        {
            IReadOnlyList<int> before = library.EncodeToIds(c.Prompt);
            IReadOnlyList<int> after = tokenizer.EncodeRaw(c.Prompt);
            Assert.Equal(before.Count, after.Count);
            for (int i = 0; i < after.Count; i++)
            {
                bool bytePiece = after[i] - first is >= 0 and < 256;
                Assert.True(bytePiece || before[i] == after[i], $"a non-byte id changed in {Show(c.Prompt)}");
            }
            Assert.NotEqual(before, after);
            fallbackPrompts++;
        }
        Assert.Equal(7, fallbackPrompts);
    }

    [Fact]
    public void Umt5_DecodeGivesEveryPromptBack()
    {
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5();
        foreach (Case c in Cases())
        {
            Assert.Equal(c.Prompt, tokenizer.Decode(c.Ids.ToArray()));
        }
    }

    [Fact]
    public void EmbeddedT5_HasNoBytePiecesSoItsLibraryIdsAreKept()
    {
        using Stream stream = EmbeddedTokenizerResources.OpenT5Spiece();
        using MemoryStream copy = new();
        stream.CopyTo(copy);

        Assert.Null(SentencePieceByteFallbackTokenizer.FindFirstBytePiece(copy.ToArray()));
    }

    [Fact]
    public void Fixture_IsForTheEmbeddedModel()
    {
        using Stream stream = EmbeddedTokenizerResources.OpenUmt5Spiece();
        string sha = Convert.ToHexStringLower(SHA256.HashData(stream));

        Assert.Equal(Fixture().GetProperty("sha256").GetString(), sha);
    }

    private static SentencePieceTokenizer Library()
    {
        using Stream stream = EmbeddedTokenizerResources.OpenUmt5Spiece();
        return SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false, addEndOfSentence: false);
    }

    private static JsonElement Fixture()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "SentencePiece", "umt5_ids.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.GetProperty("models").GetProperty(Model).Clone();
    }

    private static List<Case> Cases()
    {
        List<Case> cases = [];
        foreach (JsonElement c in Fixture().GetProperty("cases").EnumerateArray())
        {
            cases.Add(new Case(c.GetProperty("prompt").GetString()!,
                [.. c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())],
                c.GetProperty("byte_fallback").GetBoolean()));
        }
        Assert.Equal(26, cases.Count);
        return cases;
    }

    private static string Show(string s) =>
        string.Concat(s.Select(ch => ch is >= ' ' and < (char)127 ? ch.ToString() : $"\\u{(int)ch:x4}"));

    private sealed record Case(string Prompt, int[] Ids, bool ByteFallback);
}
