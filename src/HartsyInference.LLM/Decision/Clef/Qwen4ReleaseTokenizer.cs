using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>The tokenizer of a Qwen4 release directory, built the way its <c>tokenization_qwen4.py</c> builds it: the ranks of
/// <c>tiktoken.model</c>, the Qwen4 pre-tokenizer pattern, and one special token for every id from the end of the ranks up to the config's
/// <c>vocab_size</c>: the names <c>added_tokens_decoder</c> of <c>tokenizer_config.json</c> gives, <c>&lt;|reserved_token_N|&gt;</c> for the rest.
/// Text is not Unicode-normalised, as in the release's python.</summary>
internal static class Qwen4ReleaseTokenizer
{
    /// <param name="directory">A release directory with <c>tiktoken.model</c>; <c>tokenizer_config.json</c> names the special tokens when present,
    /// else only the control tokens of <see cref="Qwen4ChatEncoder.Specials"/> are named.</param>
    /// <param name="vocabSize">The model's <c>vocab_size</c>: ranks plus special slots.</param>
    public static GgufTokenizer Load(string directory, int vocabSize)
    {
        string ranksPath = Path.Combine(directory, "tiktoken.model");
        int baseTokens = TiktokenFileTokenizer.CountRanks(ranksPath);
        Dictionary<int, string> named = ReadNamedSpecials(Path.Combine(directory, "tokenizer_config.json"));
        IReadOnlyList<(string Token, int Id)> specials = TiktokenFileTokenizer.WithReservedRange(baseTokens, vocabSize - baseTokens, named);
        return TiktokenFileTokenizer.Load(ranksPath, Qwen4ChatEncoder.PreTokenPattern, specials);
    }

    private static Dictionary<int, string> ReadNamedSpecials(string configPath)
    {
        Dictionary<int, string> named = [];
        if (!File.Exists(configPath))
        {
            foreach ((string token, int id) in Qwen4ChatEncoder.Specials)
            {
                named[id] = token;
            }
            return named;
        }
        using JsonDocument config = JsonDocument.Parse(File.ReadAllText(configPath));
        if (config.RootElement.TryGetProperty("added_tokens_decoder", out JsonElement added) && added.ValueKind == JsonValueKind.Object)
        {
            foreach (JsonProperty entry in added.EnumerateObject())
            {
                if (int.TryParse(entry.Name, System.Globalization.CultureInfo.InvariantCulture, out int id)
                    && entry.Value.TryGetProperty("content", out JsonElement content) && content.GetString() is { Length: > 0 } text)
                {
                    named[id] = text;
                }
            }
        }
        return named;
    }
}
