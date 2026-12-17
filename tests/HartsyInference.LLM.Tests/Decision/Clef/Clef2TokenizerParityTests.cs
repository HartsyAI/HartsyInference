using System.Text;
using System.Text.Json;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>The tokenizer of the Clef-2 release (<c>tiktoken.model</c> plus the added tokens of <c>tokenizer_config.json</c>, 248,320 ids) against
/// the ids of <c>tests/python-reference/clef2/dump_tokenizer_cases.py</c> on 454 texts (English, Japanese, Chinese, other scripts, code, emoji, combining marks, space and newline runs up to 5,000, long texts, every added token alone, twice and inside text, reserved tokens, control characters, lone surrogates, 80 seeded mixtures): tiktoken's <c>encode(text, allowed_special="all")</c> over the same ranks,
/// pattern and special map, which is what the release's <c>tokenizer(text, add_special_tokens=False)</c> returns. Set <c>CLEF2_TIKTOKEN_MODEL</c> to
/// the release's <c>tiktoken.model</c> (its <c>tokenizer_config.json</c> and <c>config.json</c> sit beside it).</summary>
public sealed class Clef2TokenizerParityTests(ITestOutputHelper output)
{
    private const string EnvVar = "CLEF2_TIKTOKEN_MODEL";

    [RealWeightsFact(EnvVar)]
    [Trait("Category", "Integration")]
    public void Encode_EqualsTheReleasesIds_OnEveryCase()
    {
        GgufTokenizer tokenizer = Load();
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef2", "clef2_tokenizer_cases.json")));
        int cases = 0;
        List<string> failures = [];
        Dictionary<string, int> perCategory = [];
        foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string category = c.GetProperty("category").GetString()!;
            string text = c.TryGetProperty("cps", out JsonElement cps)
                ? string.Concat(cps.EnumerateArray().Select(static e => CodePoint(e.GetInt32())))
                : c.GetProperty("text").GetString()!;
            int[] expected = [.. c.GetProperty("ids").EnumerateArray().Select(static e => e.GetInt32())];

            int[] actual = tokenizer.Encode(text, addSpecial: true);

            cases++;
            perCategory[category] = perCategory.GetValueOrDefault(category) + 1;
            if (!expected.SequenceEqual(actual))
            {
                failures.Add($"case {cases} [{category}] ({Escape(text)}): expected {expected.Length} ids, got {actual.Length}");
            }
        }
        output.WriteLine($"{cases - failures.Count} of {cases} cases equal; " + string.Join(", ", perCategory.OrderBy(static p => p.Key).Select(static p => $"{p.Key} {p.Value}")));
        Assert.True(failures.Count == 0, string.Join("\n", failures.Take(8)));
        Assert.True(cases >= 300, $"only {cases} cases");
    }

    /// <summary>The Qwen3.5 tokenizer of Clef normalises text to NFC; this one does not, so the encoder must not either. A decomposed "é" is two
    /// code points (and more ids) here; normalising first would change the ids the model reads.</summary>
    [RealWeightsFact(EnvVar)]
    [Trait("Category", "Integration")]
    public void Encode_OfDecomposedText_DiffersFromTheNormalisedText()
    {
        GgufTokenizer tokenizer = Load();
        string decomposed = "cafe\u0301 decomposed";

        int[] asGiven = tokenizer.Encode(decomposed, addSpecial: true);
        int[] normalised = tokenizer.Encode(decomposed.Normalize(NormalizationForm.FormC), addSpecial: true);

        Assert.NotEqual(normalised, asGiven);
    }

    private static GgufTokenizer Load()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument config = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "config.json")));
        int vocab = config.RootElement.GetProperty("text_config").GetProperty("vocab_size").GetInt32();
        return Qwen4ReleaseTokenizer.Load(directory, vocab);
    }

    /// <summary>One code point as UTF-16, a lone surrogate included (what a .NET string can hold and Python's str can).</summary>
    private static string CodePoint(int value) => value is >= 0xD800 and <= 0xDFFF ? ((char)value).ToString() : char.ConvertFromUtf32(value);

    private static string Escape(string text) => text.Length <= 40 ? text.Replace("\n", "\\n") : text[..40].Replace("\n", "\\n") + "...";
}
