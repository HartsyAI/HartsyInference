using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The tokenizer of a Qwen4 release directory, built the way its <c>tokenization_qwen4.py</c> builds it: the ranks of
/// <c>tiktoken.model</c>, the Qwen4 pre-tokenizer pattern, and one special token for every id from the end of the ranks up to the config's
/// <c>vocab_size</c>: the names <c>added_tokens_decoder</c> of <c>tokenizer_config.json</c> gives (<see cref="TiktokenFileTokenizer.ReadAddedTokens"/>),
/// <c>&lt;|reserved_token_N|&gt;</c> for the rest. Text is not Unicode-normalised, as in the release's python.</summary>
internal static class Qwen4ReleaseTokenizer
{
    /// <param name="directory">A release directory with <c>tiktoken.model</c>; <c>tokenizer_config.json</c> names the special tokens when present,
    /// else only the control tokens of <see cref="Qwen4ChatEncoder.Specials"/> are named.</param>
    /// <param name="vocabSize">The model's <c>vocab_size</c>: ranks plus special slots.</param>
    /// <exception cref="InvalidDataException"><c>tokenizer_config.json</c> is malformed.</exception>
    public static GgufTokenizer Load(string directory, int vocabSize)
    {
        string ranksPath = Path.Combine(directory, "tiktoken.model");
        int baseTokens = TiktokenFileTokenizer.CountRanks(ranksPath);
        IReadOnlyList<(string Token, int Id)> specials = TiktokenFileTokenizer.WithReservedRange(baseTokens, vocabSize - baseTokens, NamedSpecials(directory));
        return TiktokenFileTokenizer.Load(ranksPath, Qwen4ChatEncoder.PreTokenPattern, specials);
    }

    private static Dictionary<int, string> NamedSpecials(string directory)
    {
        string configPath = Path.Combine(directory, "tokenizer_config.json");
        if (File.Exists(configPath))
        {
            return TiktokenFileTokenizer.ReadAddedTokens(File.ReadAllText(configPath), configPath, required: false).ToDictionary(static p => p.Key, static p => p.Value.Content);
        }
        Dictionary<int, string> named = [];
        foreach ((string token, int id) in Qwen4ChatEncoder.Specials)
        {
            named[id] = token;
        }
        return named;
    }
}
