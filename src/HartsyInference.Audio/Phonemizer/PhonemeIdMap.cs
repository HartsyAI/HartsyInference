using System.Text;
using System.Text.Json;

namespace HartsyInference.Audio.Phonemizer;

/// <summary>Maps IPA symbols to Piper token ids with a pad after BOS and each recognized symbol.</summary>
public sealed class PhonemeIdMap
{
    private const string Bos = "^";
    private const string Eos = "$";
    private const string Pad = "_";

    private readonly Dictionary<int, int[]> _byCodepoint = [];
    private readonly List<Cluster> _clusters = [];
    private readonly int[] _bos;
    private readonly int[] _eos;
    private readonly int[] _pad;

    private PhonemeIdMap(IReadOnlyDictionary<string, int[]> map)
    {
        foreach (KeyValuePair<string, int[]> entry in map)
        {
            if (IsSingleRune(entry.Key, out Rune rune))
            {
                _byCodepoint[rune.Value] = entry.Value;
            }
        }
        _bos = map.TryGetValue(Bos, out int[]? bos) ? bos : [1];
        _eos = map.TryGetValue(Eos, out int[]? eos) ? eos : [2];
        _pad = map.TryGetValue(Pad, out int[]? pad) ? pad : [0];
    }

    /// <summary>Builds a codepoint map without any vowel clustering rules.</summary>
    public static PhonemeIdMap FromPhonemeMap(IReadOnlyDictionary<string, int[]> phonemeIdMap)
    {
        ArgumentNullException.ThrowIfNull(phonemeIdMap);
        return new PhonemeIdMap(phonemeIdMap);
    }

    /// <summary>Loads the voice's id map and optional Piper 1.5 vowel clusters.</summary>
    public static PhonemeIdMap FromPiperConfig(Stream onnxJson)
    {
        using JsonDocument doc = JsonDocument.Parse(onnxJson);
        JsonElement map = doc.RootElement.GetProperty("phoneme_id_map");
        Dictionary<string, int[]> parsed = new(StringComparer.Ordinal);
        foreach (JsonProperty prop in map.EnumerateObject())
        {
            int[] ids = new int[prop.Value.GetArrayLength()];
            int i = 0;
            foreach (JsonElement v in prop.Value.EnumerateArray())
            {
                ids[i++] = v.GetInt32();
            }
            parsed[prop.Name] = ids;
        }

        PhonemeIdMap result = new(parsed);
        if (doc.RootElement.TryGetProperty("vowel_clusters", out JsonElement clusters) && clusters.ValueKind != JsonValueKind.Null)
        {
            foreach (JsonElement cluster in clusters.EnumerateArray())
            {
                string symbol = ReadCluster(cluster);
                parsed.TryGetValue(symbol, out int[]? ids);
                result._clusters.Add(new Cluster(symbol, ids));
            }
            result._clusters.Sort(static (a, b) => b.Symbol.Length.CompareTo(a.Symbol.Length));
        }
        return result;
    }

    /// <summary>Merges the longest declared cluster at each position and skips symbols without an id.</summary>
    public int[] Encode(string ipa)
    {
        ArgumentNullException.ThrowIfNull(ipa);
        List<int> ids = new(ipa.Length * 2 + 4);
        ids.AddRange(_bos);
        ids.AddRange(_pad);
        ReadOnlySpan<char> remaining = ipa;
        while (!remaining.IsEmpty)
        {
            int[]? mapped = ReadSymbol(ref remaining);
            if (mapped is not null)
            {
                ids.AddRange(mapped);
                ids.AddRange(_pad);
            }
        }
        ids.AddRange(_eos);
        return ids.ToArray();
    }

    private int[]? ReadSymbol(ref ReadOnlySpan<char> remaining)
    {
        foreach (Cluster cluster in _clusters)
        {
            if (remaining.StartsWith(cluster.Symbol, StringComparison.Ordinal))
            {
                // Piper merges before id lookup, so a missing cluster consumes the entire match.
                remaining = remaining[cluster.Symbol.Length..];
                return cluster.Ids;
            }
        }

        Rune.DecodeFromUtf16(remaining, out Rune rune, out int length);
        remaining = remaining[length..];
        return _byCodepoint.GetValueOrDefault(rune.Value);
    }

    private static bool IsSingleRune(string text, out Rune rune) =>
        Rune.DecodeFromUtf16(text, out rune, out int length) == System.Buffers.OperationStatus.Done && length == text.Length;

    private static string ReadCluster(JsonElement cluster)
    {
        if (cluster.ValueKind == JsonValueKind.String && cluster.GetString() is { Length: > 0 } symbol && !IsSingleRune(symbol, out _))
        {
            return symbol;
        }
        if (cluster.ValueKind != JsonValueKind.Array || cluster.GetArrayLength() < 2)
        {
            throw new JsonException("A Piper vowel cluster needs at least two phonemes.");
        }
        StringBuilder joined = new();
        foreach (JsonElement part in cluster.EnumerateArray())
        {
            if (part.ValueKind != JsonValueKind.String || !IsSingleRune(part.GetString()!, out _))
            {
                throw new JsonException("Each Piper vowel cluster component must be one Unicode codepoint.");
            }
            joined.Append(part.GetString());
        }
        return joined.ToString();
    }

    private readonly record struct Cluster(string Symbol, int[]? Ids);
}
