using System.Text;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The char-level tokenizer of <c>tests/python-reference/duo_intent_protocol_oracle.py</c>: the protocol literals and the word
/// <c>hello</c> by longest match, every other character as its code point. Both sides implement the same rules so the protocol trace needs no
/// model file.</summary>
internal sealed class DuoIntentTestTokenizer : ILlmTokenizer
{
    private readonly KeyValuePair<string, int>[] _pieces;
    private readonly Dictionary<int, string> _byId;

    public DuoIntentTestTokenizer(IReadOnlyDictionary<string, int> specials, IReadOnlyDictionary<string, int> words)
    {
        _pieces = [.. specials.Concat(words).OrderByDescending(kv => kv.Key.Length)];
        _byId = _pieces.ToDictionary(kv => kv.Value, kv => kv.Key);
    }

    public int[] Encode(string text, bool addSpecial)
    {
        List<int> ids = [];
        int i = 0;
        while (i < text.Length)
        {
            KeyValuePair<string, int>? hit = null;
            foreach (KeyValuePair<string, int> piece in _pieces)
            {
                if (i + piece.Key.Length <= text.Length && string.CompareOrdinal(text, i, piece.Key, 0, piece.Key.Length) == 0)
                {
                    hit = piece;
                    break;
                }
            }
            if (hit is { } match)
            {
                ids.Add(match.Value);
                i += match.Key.Length;
            }
            else
            {
                ids.Add(text[i]);
                i++;
            }
        }
        return [.. ids];
    }

    public int[] EncodeOrdinary(string text) => Encode(text, false);

    public byte[]? TokenBytes(int id, bool includeSpecial) =>
        Encoding.UTF8.GetBytes(_byId.TryGetValue(id, out string? literal) ? literal : ((char)id).ToString());

    public string Decode(IReadOnlyList<int> ids) => string.Concat(ids.Select(id => _byId.TryGetValue(id, out string? s) ? s : ((char)id).ToString()));

    public int? SpecialId(string token) => _pieces.FirstOrDefault(kv => kv.Key == token) is { Key: not null } kv ? kv.Value : null;

    public int? BosId => null;

    public int? EosId => null;

    public IReadOnlyList<int> StopIds => [];

    public string? BosToken => null;

    public string? EosToken => null;
}
