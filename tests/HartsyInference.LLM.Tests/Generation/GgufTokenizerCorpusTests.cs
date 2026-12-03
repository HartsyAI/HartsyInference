using System.Text.Json;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Generation;

/// <summary>The tokenizer a Qwen3.5-family GGUF carries (here the SenseNova-Loop-9B Q4_K_M, <c>SENSENOVA_LOOP_GGUF</c>) against the ids the Hugging Face
/// <c>tokenizers</c> library gives a mixed corpus (<c>tools/sensenova_loop/tokenizer_corpus.py</c>: paragraph breaks, digits, code, CRLF, CJK, emoji,
/// combining marks, Indic and Thai text, chat-template and tool-call markup). Two reference files: the Qwen3.5 base tokenizer (<c>Qwen/Qwen3.5-0.8B</c>) and
/// the SenseNova-Loop-9B release's own <c>tokenizer.json</c>, whose split regex lacks the <c>\p{M}</c> the base and llama.cpp's <c>qwen35</c> have.</summary>
[Trait("Category", "Integration")]
public sealed class GgufTokenizerCorpusTests(ITestOutputHelper output)
{
    private const string GgufVariable = "SENSENOVA_LOOP_GGUF";

    private sealed record Case(string Text, int[] Ids);

    private static List<Case> ReadCorpus(string name) =>
        [.. JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "SenseNovaLoop", name))).RootElement.EnumerateArray()
            .Select(e => new Case(e.GetProperty("text").GetString()!, [.. e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32())]))];

    private List<string> Differences(string corpus)
    {
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(Environment.GetEnvironmentVariable(GgufVariable)!);
        HartsyInference.ModelAssets.Tokenizers.ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(handle.Metadata);
        List<string> different = [];
        foreach (Case c in ReadCorpus(corpus))
        {
            int[] got = tokenizer.Encode(c.Text, addSpecial: true);
            if (got.SequenceEqual(c.Ids)) continue;
            int first = Enumerable.Range(0, Math.Min(got.Length, c.Ids.Length)).Cast<int?>().FirstOrDefault(i => got[i!.Value] != c.Ids[i.Value]) ?? Math.Min(got.Length, c.Ids.Length);
            string line = $"{corpus}: \"{c.Text.Replace("\n", "\n").Replace("\r", "\r")[..Math.Min(48, c.Text.Length)]}\" differs at {first}: reference [{string.Join(",", c.Ids.Skip(first).Take(5))}] engine [{string.Join(",", got.Skip(first).Take(5))}]";
            output.WriteLine(line);
            different.Add(line);
        }
        output.WriteLine($"{corpus}: {different.Count} of {ReadCorpus(corpus).Count} texts differ");
        return different;
    }

    [RealWeightsFact(GgufVariable)]
    public void Qwen35GgufTokenizer_MatchesTheQwen35BaseTokenizer() =>
        Assert.Empty(Differences("tokenizer_corpus_qwen35_base.json"));

    [RealWeightsFact(GgufVariable)]
    public void Qwen35GgufTokenizer_AgainstTheSenseNovaReleaseTokenizer_DiffersOnlyOnTheIndicAndThaiText()
    {
        // The release tokenizer.json's split regex lacks the combining-mark class; that text is the only one allowed to differ.
        List<string> different = Differences("tokenizer_corpus_sensenova_release.json");
        Assert.Single(different);
        Assert.Contains("ह", different[0], StringComparison.Ordinal);   // ordinal: a culture-sensitive search will not match a base letter inside a grapheme
    }
}
