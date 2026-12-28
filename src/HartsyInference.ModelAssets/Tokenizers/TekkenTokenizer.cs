using System.Text.Json;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Reads a native Tekken rank table with its reserved prefix and checkpoint-supplied split pattern.</summary>
public static class TekkenTokenizer
{
    /// <summary>Loads a complete Tekken vocabulary as the shared byte-level BPE tokenizer.</summary>
    public static GgufTokenizer Load(string path, int? expectedVocabulary = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using FileStream file = File.OpenRead(path);
        using JsonDocument document = JsonDocument.Parse(file);
        JsonElement root = document.RootElement;
        JsonElement config = root.GetProperty("config");
        int vocabulary = config.GetProperty("default_vocab_size").GetInt32();
        if (expectedVocabulary is int expected && vocabulary != expected)
            throw new InvalidDataException($"Tekken vocabulary has {vocabulary} IDs but the model expects {expected}.");
        int specialCount = config.GetProperty("default_num_special_tokens").GetInt32();
        string pattern = config.GetProperty("pattern").GetString() ?? throw new InvalidDataException("Tekken has no split pattern.");
        JsonElement ranks = root.GetProperty("vocab");
        JsonElement controls = root.GetProperty("special_tokens");
        if (specialCount < 1 || vocabulary - specialCount < 256 || ranks.GetArrayLength() < vocabulary - specialCount
            || controls.GetArrayLength() != specialCount || string.IsNullOrWhiteSpace(pattern))
        {
            throw new InvalidDataException("Tekken does not describe a complete dense vocabulary and reserved prefix.");
        }

        byte[][] pieces = new byte[vocabulary - specialCount][];
        int rank = 0;
        foreach (JsonElement token in ranks.EnumerateArray())
        {
            if (rank == pieces.Length) break;
            if (token.GetProperty("rank").GetInt32() != rank)
                throw new InvalidDataException($"Expected Tekken mergeable rank {rank}.");
            pieces[rank++] = token.GetProperty("token_bytes").GetBytesFromBase64();
        }
        List<(string Token, int Id)> specials = new(specialCount);
        HashSet<string> seen = new(StringComparer.Ordinal);
        foreach (JsonElement token in controls.EnumerateArray())
        {
            int id = token.GetProperty("rank").GetInt32();
            string literal = token.GetProperty("token_str").GetString() ?? "";
            if (id != specials.Count || literal.Length == 0 || !seen.Add(literal))
                throw new InvalidDataException("Tekken special token IDs must be dense and literals unique.");
            specials.Add((literal, id));
        }
        if (!seen.Contains("<s>") || !seen.Contains("</s>"))
            throw new InvalidDataException("Tekken special token table is missing BOS or EOS.");

        byte[] json = TiktokenConverter.BuildJson(pieces, specialCount, pattern, normalizer: null, specials);
        using MemoryStream bytes = new(json);
        return HfTokenizerJson.LoadByteLevelBpe(bytes, bosToken: "<s>", eosToken: "</s>");
    }
}
