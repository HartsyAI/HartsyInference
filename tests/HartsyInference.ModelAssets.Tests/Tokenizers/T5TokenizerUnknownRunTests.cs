using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;
using Microsoft.ML.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>The embedded base T5 model against what every base-T5 model loads upstream, from
/// <c>Fixtures/SentencePiece/t5_ids.json</c>, made by <c>tools/tokenizers/dump_t5_ids.py</c> in Docker: each model's own
/// tokenizer folder through sentencepiece, transformers and tokenizers. sentencepiece covers a run of characters the
/// vocabulary does not have with one unknown id; Microsoft.ML.Tokenizers gives one per character.</summary>
public sealed class T5TokenizerUnknownRunTests
{
    private const int CaseCount = 41;
    private const int ModelCount = 8;

    [Fact]
    public void BaseT5_MatchesEveryModelsUpstreamTokenizerOnEveryPrompt()
    {
        using T5Tokenizer tokenizer = new();
        string[] prompts = Prompts();
        int columns = 0;
        foreach (JsonProperty model in Fixture().GetProperty("models").EnumerateObject())
        {
            foreach (string column in new[] { "spm", "transformers", "tokenizers" })
            {
                if (!model.Value.TryGetProperty(column, out JsonElement rows))
                {
                    continue;
                }
                int[][] ids = [.. rows.EnumerateArray().Select(r => r.EnumerateArray().Select(e => e.GetInt32()).ToArray())];
                for (int i = 0; i < prompts.Length; i++)
                {
                    Assert.True(ids[i].SequenceEqual(tokenizer.EncodeRaw(prompts[i])),
                        $"{model.Name} {column}: ids differ for {Show(prompts[i])}");
                }
                columns++;
            }
        }
        Assert.Equal(ModelCount, Fixture().GetProperty("models").EnumerateObject().Count());
        Assert.Equal(21, columns);
    }

    [Fact]
    public void PromptsWithoutAnUnknownRun_KeepTheLibraryIds()
    {
        SentencePieceTokenizer library = Library();
        using T5Tokenizer tokenizer = new();
        int kept = 0;
        foreach (string prompt in Prompts())
        {
            int[] before = [.. library.EncodeToIds(prompt)];
            bool hasRun = before.Zip(before.Skip(1))
                .Any(p => p.First == T5Tokenizer.UnkTokenId && p.Second == T5Tokenizer.UnkTokenId);
            Assert.Equal(!hasRun, before.SequenceEqual(tokenizer.EncodeRaw(prompt)));
            kept += hasRun ? 0 : 1;
        }
        Assert.Equal(25, kept);
    }

    [Fact]
    public void LatinPrompts_KeepTheirIds()
    {
        SentencePieceTokenizer library = Library();
        using T5Tokenizer tokenizer = new();
        List<string> latin = [.. Cases().Where(c => c.Kind == "latin").Select(c => c.Prompt)];
        Assert.Equal(6, latin.Count);
        foreach (string prompt in latin)
        {
            Assert.Equal(library.EncodeToIds(prompt), tokenizer.EncodeRaw(prompt));
        }
    }

    [Fact]
    public void AnUnknownRun_IsOneUnknownId()
    {
        using T5Tokenizer tokenizer = new();

        Assert.Equal([3, 2, 661, 15, 7], tokenizer.EncodeRaw("ᚠᛇᚻ runes"));
        Assert.Equal([3, 2], tokenizer.EncodeRaw("一只猫坐在窗台上"));
    }

    [Fact]
    public void Fixture_IsForTheEmbeddedModel()
    {
        using Stream stream = EmbeddedTokenizerResources.OpenT5Spiece();
        string sha = Convert.ToHexStringLower(SHA256.HashData(stream));

        foreach (JsonProperty model in Fixture().GetProperty("models").EnumerateObject())
        {
            if (model.Value.GetProperty("files").TryGetProperty("spiece.model", out JsonElement file))
            {
                Assert.Equal(sha, file.GetString());
            }
        }
    }

    private static SentencePieceTokenizer Library()
    {
        // The library as T5Tokenizer used it before: the same patched model, its ids unmerged.
        using Stream stream = EmbeddedTokenizerResources.OpenT5Spiece();
        using MemoryStream patched = T5Tokenizer.PatchT5ProtobufStream(stream);
        patched.Position = 0;
        return SentencePieceTokenizer.Create(patched, addBeginningOfSentence: false, addEndOfSentence: false);
    }

    private static JsonElement Fixture()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "SentencePiece", "t5_ids.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.Clone();
    }

    private static List<(string Kind, string Prompt)> Cases()
    {
        List<(string Kind, string Prompt)> cases =
            [.. Fixture().GetProperty("cases").EnumerateArray()
                .Select(c => (c.GetProperty("kind").GetString()!, c.GetProperty("prompt").GetString()!))];
        Assert.Equal(CaseCount, cases.Count);
        return cases;
    }

    private static string[] Prompts() => [.. Cases().Select(c => c.Prompt)];

    private static string Show(string s) =>
        string.Concat(s.Select(ch => ch is >= ' ' and < (char)127 ? ch.ToString() : $"\\u{(int)ch:x4}"));
}
