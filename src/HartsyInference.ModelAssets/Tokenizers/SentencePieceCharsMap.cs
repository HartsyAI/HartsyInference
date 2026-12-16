using System.Buffers.Binary;
using System.Text;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>SentencePiece's precompiled normalization map (the <c>precompiled_charsmap</c> of a tokenizer.json <c>Precompiled</c> normalizer, or the
/// <c>precompiled_charsmap</c> of a <c>.model</c> file's normalizer spec): a prefix-key rewrite of the input, such as NFKC with the T5 and Cohere
/// additions. The same format serves every SentencePiece tokenizer, so T5-family text encoders can use this reader as it stands.
///
/// <para>Layout: a little-endian <c>uint32</c> size of the trie in bytes, the trie (a darts-clone double array of <c>uint32</c> units whose leaf values are
/// offsets into the pool), then the pool: NUL-terminated UTF-8 replacements. A key that is a prefix of the text is
/// replaced by its pool string; text with no key keeps its next character.</para>
///
/// <para>The lookup follows Hugging Face's <c>Precompiled</c> normalizer (what the upstream processors run), not SentencePiece's own longest match across
/// the whole text: per extended grapheme cluster, see <see cref="Normalize"/>. The unit tests hold it to cases made by that library.</para></summary>
public sealed class SentencePieceCharsMap
{
    private readonly uint[] _units;
    private readonly byte[] _pool;

    private SentencePieceCharsMap(uint[] units, byte[] pool)
    {
        _units = units;
        _pool = pool;
    }

    /// <summary>Reads a charsmap from its base64 text.</summary>
    public static SentencePieceCharsMap FromBase64(string base64) => FromBytes(Convert.FromBase64String(base64));

    /// <summary>Reads a charsmap from its bytes.</summary>
    /// <exception cref="InvalidDataException">The blob is shorter than its header says, or holds no trie.</exception>
    public static SentencePieceCharsMap FromBytes(ReadOnlySpan<byte> blob)
    {
        if (blob.Length < 4)
        {
            throw new InvalidDataException("A charsmap starts with the 4-byte size of its trie.");
        }
        uint trieBytes = BinaryPrimitives.ReadUInt32LittleEndian(blob[..4]);
        if (trieBytes < 4 || trieBytes % 4 != 0 || trieBytes > blob.Length - 4)
        {
            throw new InvalidDataException($"The charsmap names a {trieBytes}-byte trie in a {blob.Length}-byte blob.");
        }
        uint[] units = new uint[trieBytes / 4];
        for (int i = 0; i < units.Length; i++)
        {
            units[i] = BinaryPrimitives.ReadUInt32LittleEndian(blob.Slice(4 + i * 4, 4));
        }
        return new SentencePieceCharsMap(units, blob[(4 + (int)trieBytes)..].ToArray());
    }

    /// <summary>Rewrites <paramref name="text"/> by the map, as the Hugging Face <c>Precompiled</c> normalizer does: per extended grapheme cluster, a cluster
    /// of under six bytes is looked up whole and replaced by its map entry; otherwise (and when the cluster has no entry) each of its characters is looked
    /// up alone. A lookup takes the first, that is the shortest, key that prefixes the text.</summary>
    public string Normalize(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        StringBuilder result = new(text.Length + 8);
        System.Globalization.TextElementEnumerator clusters = System.Globalization.StringInfo.GetTextElementEnumerator(text);
        while (clusters.MoveNext())
        {
            string cluster = (string)clusters.Current;
            if (Encoding.UTF8.GetByteCount(cluster) < 6 && TryReplace(cluster, out string? whole))
            {
                result.Append(whole);
                continue;
            }
            foreach (Rune rune in cluster.EnumerateRunes())
            {
                string character = rune.ToString();
                result.Append(TryReplace(character, out string? part) ? part : character);
            }
        }
        return result.ToString();
    }

    private bool TryReplace(string chunk, out string? replacement)
    {
        replacement = null;
        byte[] bytes = Encoding.UTF8.GetBytes(chunk);
        if (!TryShortestMatch(bytes, out int poolOffset))
        {
            return false;
        }
        if (poolOffset < 0 || poolOffset >= _pool.Length)
        {
            throw new InvalidDataException($"The charsmap points at pool offset {poolOffset} in a {_pool.Length}-byte pool.");
        }
        int end = poolOffset;
        while (end < _pool.Length && _pool[end] != 0)
        {
            end++;
        }
        replacement = Encoding.UTF8.GetString(_pool, poolOffset, end - poolOffset);
        return true;
    }

    /// <summary>The first (shortest) key that prefixes <paramref name="text"/>: the offset of its replacement in the pool.</summary>
    private bool TryShortestMatch(ReadOnlySpan<byte> text, out int poolOffset)
    {
        poolOffset = 0;
        // darts-clone: a unit holds a label (low byte, high bit for a leaf), a has-leaf flag (bit 8), an offset (bits 10 up, shifted by bit 9) or a value.
        uint unit = _units[0];
        long node = Offset(unit);
        for (int i = 0; i < text.Length; i++)
        {
            node ^= text[i];
            if (node >= _units.Length)
            {
                return false;
            }
            unit = _units[node];
            if ((unit & 0x800000FF) != text[i])
            {
                return false;
            }
            node ^= Offset(unit);
            if (((unit >> 8) & 1) == 1)
            {
                if (node >= _units.Length)
                {
                    return false;
                }
                poolOffset = (int)(_units[node] & 0x7FFFFFFF);
                return true;
            }
        }
        return false;
    }

    private static long Offset(uint unit) => (unit >> 10) << (int)((unit & (1u << 9)) >> 6);
}
