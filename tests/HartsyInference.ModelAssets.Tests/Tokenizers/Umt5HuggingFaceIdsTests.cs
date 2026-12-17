using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>The embedded umT5 with <see cref="SentencePieceIdOptions.HuggingFaceFast"/> and
/// <see cref="PythonTextClean.PromptClean"/>, against <c>Fixtures/SentencePiece/umt5_hf_ids.json</c>: Hugging Face
/// <c>tokenizers</c> on each model's own <c>tokenizer.json</c> (in Docker) and real ftfy 6.2.0 with the upstream
/// <c>prompt_clean</c> chain, made by <c>tools/tokenizers/dump_hf_prompt_ids.py</c>.</summary>
public sealed class Umt5HuggingFaceIdsTests
{
    private const int CaseCount = 66;

    [Fact]
    public void HuggingFaceFast_MatchesEachModelsTokenizerJsonOnRawAndCleanedPrompts()
    {
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5(512, SentencePieceIdOptions.HuggingFaceFast);
        List<Case> cases = Cases();
        int models = 0;
        foreach (JsonProperty model in Fixture().GetProperty("models").EnumerateObject())
        {
            int[][] raw = Rows(model.Value, "prompt_ids");
            int[][] clean = Rows(model.Value, "clean_ids");
            for (int i = 0; i < cases.Count; i++)
            {
                Assert.True(raw[i].SequenceEqual(tokenizer.EncodeRaw(cases[i].Prompt)),
                    $"{model.Name}: ids differ for {Show(cases[i].Prompt)}");
                Assert.True(clean[i].SequenceEqual(tokenizer.EncodeRaw(cases[i].Clean)),
                    $"{model.Name}: ids differ for {Show(cases[i].Clean)}");
            }
            models++;
        }
        Assert.Equal(3, models);
    }

    [Fact]
    public void PromptClean_MatchesFtfyOnEveryCaseItClaims()
    {
        foreach (Case c in Cases().Where(c => c.Kind != "not_covered"))
        {
            Assert.True(c.Clean == PythonTextClean.PromptClean(c.Prompt), $"cleaning differs for {Show(c.Prompt)}");
        }
    }

    [Fact]
    public void PromptClean_StillDiffersFromFtfyOnTheFixesItDoesNotClaim()
    {
        List<Case> notCovered = [.. Cases().Where(c => c.Kind == "not_covered")];
        Assert.Equal(2, notCovered.Count);
        foreach (Case c in notCovered)
        {
            Assert.NotEqual(c.Clean, PythonTextClean.PromptClean(c.Prompt));
        }
    }

    [Fact]
    public void PromptClean_TurnsALoneSurrogateIntoTheReplacementCharacterAsFtfy()
    {
        // ftfy.fix_text gives U+FFFD here; .NET's NFC alone would throw. Noncharacters stay, as in Python.
        Assert.Equal("a\uFFFD b", PythonTextClean.PromptClean("a\uD83D b"));
        Assert.Equal("x\uFFFDy", PythonTextClean.PromptClean("x\uDC00y"));
        Assert.Equal("x\uFFFEy", PythonTextClean.PromptClean("x\uFFFEy"));
    }

    [Fact]
    public void OrdinaryPrompts_KeepTheirIds()
    {
        using T5Tokenizer before = T5Tokenizer.CreateUmt5(512);
        using T5Tokenizer after = T5Tokenizer.CreateUmt5(512, SentencePieceIdOptions.HuggingFaceFast);
        List<Case> ordinary = [.. Cases().Where(c => c.Kind == "ordinary")];
        Assert.Equal(12, ordinary.Count);
        foreach (Case c in ordinary)
        {
            Assert.Equal(before.EncodeRaw(c.Prompt), after.EncodeRaw(PythonTextClean.PromptClean(c.Prompt)));
        }
    }

    [Fact]
    public void ModelFileOptions_AreTheDefaultAndKeepSentencePieceIds()
    {
        using T5Tokenizer byDefault = T5Tokenizer.CreateUmt5(512);
        using T5Tokenizer explicitly = T5Tokenizer.CreateUmt5(512, SentencePieceIdOptions.ModelFile);
        foreach (Case c in Cases())
        {
            Assert.Equal(byDefault.EncodeRaw(c.Prompt), explicitly.EncodeRaw(c.Prompt));
        }
        // sentencepiece keeps a run of spaces as one piece; the Hugging Face file collapses it to the word marker.
        Assert.Equal([18481], byDefault.EncodeRaw("   "));
        using T5Tokenizer fast = T5Tokenizer.CreateUmt5(512, SentencePieceIdOptions.HuggingFaceFast);
        Assert.Equal([273], fast.EncodeRaw("   "));
    }

    [Fact]
    public void Fixture_CoversEveryKindAndTheSentencePiecePrompts()
    {
        List<Case> cases = Cases();
        Assert.Equal(26, cases.Count(c => c.Kind == "sentencepiece"));
        foreach (string kind in new[] { "multi_line", "emoji", "double_spaces", "html", "long_chinese", "curly_quotes",
                     "full_width", "wan_negative", "terminal_escape", "primes", "brackets" })
        {
            Assert.Contains(cases, c => c.Kind == kind);
        }
    }

    private static JsonElement Fixture()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "SentencePiece", "umt5_hf_ids.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.Clone();
    }

    private static List<Case> Cases()
    {
        List<Case> cases = [];
        foreach (JsonElement c in Fixture().GetProperty("cases").EnumerateArray())
        {
            cases.Add(new Case(c.GetProperty("kind").GetString()!, c.GetProperty("prompt").GetString()!,
                c.GetProperty("clean").GetString()!));
        }
        Assert.Equal(CaseCount, cases.Count);
        return cases;
    }

    private static int[][] Rows(JsonElement model, string field) =>
        [.. model.GetProperty(field).EnumerateArray().Select(r => r.EnumerateArray().Select(e => e.GetInt32()).ToArray())];

    private static string Show(string s) =>
        string.Concat(s.Select(ch => ch is >= ' ' and < (char)127 ? ch.ToString() : $"\\u{(int)ch:x4}"));

    private sealed record Case(string Kind, string Prompt, string Clean);
}
