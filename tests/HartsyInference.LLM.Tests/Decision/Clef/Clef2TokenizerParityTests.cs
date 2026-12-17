using System.Text;
using System.Text.Json;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>The tokenizer of the Clef-2 release (<c>tiktoken.model</c> plus the added tokens of <c>tokenizer_config.json</c>, 248,320 ids) against
/// the ids of <c>tests/python-reference/clef2/dump_tokenizer_cases.py</c>: tiktoken's <c>encode(text, allowed_special="all")</c> over the same ranks,
/// pattern and special map, which is what the release's <c>tokenizer(text, add_special_tokens=False)</c> returns. Set <c>CLEF2_TIKTOKEN_MODEL</c> to
/// the release's <c>tiktoken.model</c> (its <c>tokenizer_config.json</c> and <c>config.json</c> sit beside it).</summary>
public sealed class Clef2TokenizerParityTests
{
    private const string EnvVar = "CLEF2_TIKTOKEN_MODEL";

    [RealWeightsFact(EnvVar)]
    [Trait("Category", "Integration")]
    public void Encode_EqualsTheReleasesIds_OnEveryCase()
    {
        GgufTokenizer tokenizer = Load();
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef2", "clef2_tokenizer_cases.json")));
        int cases = 0;
        foreach (JsonElement c in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            int[] expected = [.. c.GetProperty("ids").EnumerateArray().Select(static e => e.GetInt32())];

            int[] actual = tokenizer.Encode(text, addSpecial: true);

            Assert.True(expected.SequenceEqual(actual), $"case {cases} ({Escape(text)}): expected [{string.Join(",", expected)}] got [{string.Join(",", actual)}]");
            cases++;
        }
        Assert.True(cases >= 17);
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

    private static string Escape(string text) => text.Length <= 40 ? text.Replace("\n", "\\n") : text[..40].Replace("\n", "\\n") + "...";
}
