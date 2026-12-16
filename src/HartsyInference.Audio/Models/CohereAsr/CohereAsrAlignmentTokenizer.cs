using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>The text side of word timing: how a transcript is cut into words, and the CTC labels of each word.
///
/// <para>Words come from the decoder's own tokenizer for text with spaces (the normalized text split at its word-start marks), and for Chinese and
/// Japanese, which have none, from the tokenizer's pieces, a character outside the vocabulary (several byte-fallback pieces) rejoined into one. Labels
/// come from the separate alignment tokenizer, a 14.7k-piece BPE trained for the CTC head: each word is NFKC-normalized and case-folded, passed
/// through the tokenizer's own normalizer (whitespace collapsed, punctuation and symbols dropped except a decimal point between digits), then encoded
/// with the word-start piece taken out, because that piece is the CTC blank.</para>
///
/// <para>The tokenizer file's normalizer chain is run as written: the three <c>Replace</c> patterns, <c>Strip</c>, the <c>Precompiled</c> SentencePiece
/// character map (read by <see cref="SentencePieceCharsMap"/>, so its rewrites are the library's and not an approximation by NFKC), then the word-start mark
/// in front and in place of each space. The cases in the unit tests were made by the <c>tokenizers</c> library on the same file.</para></summary>
public sealed class CohereAsrAlignmentTokenizer
{
    private const string WordStart = "▁";

    // The first Replace normalizer, as a .NET pattern. The other two are done by rune below: the file's Rust patterns work on code points, and a .NET pattern
    // sees a character outside the BMP as two surrogates (category C), which would delete every such letter.
    private static readonly Regex Whitespace = new(@"[\s\x1C-\x1F]+", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly SentencePieceBpeTokenizer _alignment;
    private readonly SentencePieceBpeTokenizer _text;
    private readonly SentencePieceCharsMap _charsMap;

    /// <summary>The blank of the CTC head: the alignment vocabulary's word-start piece.</summary>
    public int BlankId { get; }

    private CohereAsrAlignmentTokenizer(SentencePieceBpeTokenizer alignment, SentencePieceBpeTokenizer text, SentencePieceCharsMap charsMap)
    {
        _alignment = alignment;
        _text = text;
        _charsMap = charsMap;
        int[] blank = alignment.EncodeOrdinary(WordStart);
        if (blank.Length != 1)
        {
            throw new InvalidDataException($"The alignment tokenizer should have one piece for '{WordStart}'; it has {blank.Length}.");
        }
        BlankId = blank[0];
    }

    /// <summary>Loads <c>alignment_tokenizer/tokenizer.json</c> from a model folder and the decoder's own <c>tokenizer.json</c>.</summary>
    public static CohereAsrAlignmentTokenizer FromFolder(string folder)
    {
        string alignmentPath = Path.Combine(folder, "alignment_tokenizer", "tokenizer.json");
        string textPath = Path.Combine(folder, "tokenizer.json");
        foreach (string path in new[] { alignmentPath, textPath })
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException($"Word timestamps need '{path}'.", path);
            }
        }
        SentencePieceBpeOptions options = new() { Strict = false };
        return new CohereAsrAlignmentTokenizer(SentencePieceBpeTokenizer.FromFile(alignmentPath, options), SentencePieceBpeTokenizer.FromFile(textPath, options),
            ReadCharsMap(alignmentPath));
    }

    /// <summary>The <c>Precompiled</c> normalizer's character map of a tokenizer.json.</summary>
    internal static SentencePieceCharsMap ReadCharsMap(string tokenizerJsonPath)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(tokenizerJsonPath));
        if (document.RootElement.TryGetProperty("normalizer", out JsonElement normalizer) && normalizer.TryGetProperty("normalizers", out JsonElement chain))
        {
            foreach (JsonElement step in chain.EnumerateArray())
            {
                if (step.TryGetProperty("type", out JsonElement type) && type.GetString() == "Precompiled")
                {
                    return SentencePieceCharsMap.FromBase64(step.GetProperty("precompiled_charsmap").GetString()
                        ?? throw new InvalidDataException($"'{tokenizerJsonPath}' has a Precompiled normalizer without a charsmap."));
                }
            }
        }
        throw new InvalidDataException($"'{tokenizerJsonPath}' has no Precompiled normalizer; the alignment tokenizer's normalizer chain is not the one this reader follows.");
    }

    /// <summary>Whether a language code names a language written without spaces between words (Chinese and Japanese), so its words are cut by character.</summary>
    public static bool IsNoSpaceLanguage(string language)
    {
        string code = language.Trim().ToLowerInvariant();
        return code.StartsWith("ja", StringComparison.Ordinal) || code.StartsWith("zh", StringComparison.Ordinal);
    }

    /// <summary>Whether <paramref name="text"/> is mostly Chinese characters and kana, for a transcript whose language was not given: the model does not
    /// report the language it detected, so the script decides how its words are cut and its chunks joined.</summary>
    public static bool IsChineseOrJapaneseScript(string text)
    {
        int letters = 0, han = 0;
        foreach (Rune rune in text.EnumerateRunes())
        {
            if (Rune.GetUnicodeCategory(rune) is System.Globalization.UnicodeCategory.UppercaseLetter or System.Globalization.UnicodeCategory.LowercaseLetter
                or System.Globalization.UnicodeCategory.TitlecaseLetter or System.Globalization.UnicodeCategory.ModifierLetter or System.Globalization.UnicodeCategory.OtherLetter)
            {
                letters++;
                if (IsChineseOrJapaneseCharacter(rune.Value))
                {
                    han++;
                }
            }
        }
        return 2 * han > letters;
    }

    private static bool IsChineseOrJapaneseCharacter(int c) =>
        c is >= 0x4E00 and <= 0x9FFF or >= 0x3400 and <= 0x4DBF or >= 0x20000 and <= 0x2A6DF or >= 0x2A700 and <= 0x2B73F or >= 0x2B740 and <= 0x2B81F
            or >= 0x2B820 and <= 0x2CEAF or >= 0xF900 and <= 0xFAFF or >= 0x2F800 and <= 0x2FA1F or >= 0x3040 and <= 0x30FF or >= 0x31F0 and <= 0x31FF
            or >= 0xFF66 and <= 0xFF9F;

    /// <summary>The words of <paramref name="text"/> with the CTC labels of each (none for a word of punctuation only), cut by whitespace or, when
    /// <paramref name="noSpace"/>, by tokenizer piece.</summary>
    public IReadOnlyList<(string Word, int[] Labels)> Words(string text, bool noSpace)
    {
        List<(string, int[])> result = [];
        foreach (string word in noSpace ? SplitByPiece(text) : SplitBySpace(text))
        {
            result.Add((word, Labels(word)));
        }
        return result;
    }

    private static IEnumerable<string> SplitBySpace(string text) =>
        text.Normalize(NormalizationForm.FormKC).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

    /// <summary>The decoder tokenizer's pieces of the text, one word each, with the run of byte-fallback pieces that spells one character joined and
    /// that character taken as a word of its own.</summary>
    private List<string> SplitByPiece(string text)
    {
        string prepared = WordStart + string.Join(' ', text.Normalize(NormalizationForm.FormKC).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        List<string> words = [];
        List<byte> pending = [];
        foreach (int id in _text.EncodeOrdinary(prepared))
        {
            byte[] bytes = _text.TokenBytes(id, includeSpecial: true) ?? [];
            string piece = Encoding.UTF8.GetString(bytes);
            if (piece == "�")
            {
                pending.AddRange(bytes);
                continue;
            }
            Flush(pending, words);
            // The decoder turns the word-start mark into a space and strips one leading space.
            words.Add(piece.StartsWith(' ') || piece.StartsWith(WordStart, StringComparison.Ordinal) ? piece[1..] : piece);
        }
        Flush(pending, words);
        return words;
    }

    private static void Flush(List<byte> pending, List<string> words)
    {
        if (pending.Count == 0)
        {
            return;
        }
        foreach (Rune rune in Encoding.UTF8.GetString([.. pending]).EnumerateRunes())
        {
            words.Add(rune.ToString());
        }
        pending.Clear();
    }

    /// <summary>The CTC labels of one word, blank excluded.</summary>
    private int[] Labels(string word)
    {
        // NFKC and casefold come first, as in the head's training; the tokenizer's own normalizer follows.
        return [.. Encode(CaseFold(word.Normalize(NormalizationForm.FormKC))).Where(id => id != BlankId)];
    }

    private static bool IsNumber(Rune rune) =>
        Rune.GetUnicodeCategory(rune) is System.Globalization.UnicodeCategory.DecimalDigitNumber or System.Globalization.UnicodeCategory.OtherNumber;

    /// <summary>The Arabic decimal separator (U+066B) between two digits becomes a point: <c>(?&lt;=[\p{Nd}\p{No}])٫(?=[\p{Nd}\p{No}])</c> → <c>.</c>.</summary>
    private static string ArabicDecimalToPoint(string text)
    {
        List<Rune> runes = [.. text.EnumerateRunes()];
        StringBuilder result = new(text.Length);
        for (int i = 0; i < runes.Count; i++)
        {
            bool between = runes[i].Value == 0x066B && i > 0 && i + 1 < runes.Count && IsNumber(runes[i - 1]) && IsNumber(runes[i + 1]);
            result.Append(between ? "." : runes[i].ToString());
        }
        return result.ToString();
    }

    /// <summary>Drops every control, punctuation and symbol character except a point between two digits (and drops every other point):
    /// <c>[[\p{C}\p{P}\p{S}]&amp;&amp;[^.]]|\.(?![\p{Nd}\p{No}])|(?&lt;![\p{Nd}\p{No}])\.</c> → empty.</summary>
    private static string DropPunctuation(string text)
    {
        List<Rune> runes = [.. text.EnumerateRunes()];
        StringBuilder result = new(text.Length);
        for (int i = 0; i < runes.Count; i++)
        {
            Rune rune = runes[i];
            bool drop;
            if (rune.Value == '.')
            {
                drop = !(i > 0 && i + 1 < runes.Count && IsNumber(runes[i - 1]) && IsNumber(runes[i + 1]));
            }
            else
            {
                System.Globalization.UnicodeCategory category = Rune.GetUnicodeCategory(rune);
                drop = category is >= System.Globalization.UnicodeCategory.ConnectorPunctuation and <= System.Globalization.UnicodeCategory.OtherPunctuation
                    or System.Globalization.UnicodeCategory.MathSymbol or System.Globalization.UnicodeCategory.CurrencySymbol
                    or System.Globalization.UnicodeCategory.ModifierSymbol or System.Globalization.UnicodeCategory.OtherSymbol
                    or System.Globalization.UnicodeCategory.Control or System.Globalization.UnicodeCategory.Format
                    or System.Globalization.UnicodeCategory.Surrogate or System.Globalization.UnicodeCategory.PrivateUse
                    or System.Globalization.UnicodeCategory.OtherNotAssigned;
            }
            if (!drop)
            {
                result.Append(rune.ToString());
            }
        }
        return result.ToString();
    }

    /// <summary>The tokenizer's normalizer chain on <paramref name="text"/>; empty when nothing is left after the punctuation is dropped.</summary>
    internal string NormalizeForAlignment(string text) => Normalize(text, _charsMap);

    /// <summary><see cref="NormalizeForAlignment"/> with a given character map, for tests that have the map but not the model.</summary>
    internal static string Normalize(string text, SentencePieceCharsMap charsMap)
    {
        text = Whitespace.Replace(text, " ");
        text = DropPunctuation(ArabicDecimalToPoint(text)).Trim();
        if (text.Length == 0)
        {
            return string.Empty;
        }
        return WordStart + charsMap.Normalize(text).Replace(" ", WordStart, StringComparison.Ordinal);
    }

    /// <summary>The alignment ids of <paramref name="text"/>, as <c>tokenizer.encode(text, add_special_tokens=False)</c> gives them.</summary>
    internal int[] Encode(string text)
    {
        string normalized = NormalizeForAlignment(text);
        return normalized.Length == 0 ? [] : _alignment.EncodeOrdinary(normalized);
    }

    /// <summary>Python's <c>str.casefold</c> for the characters that differ from lower-casing in the languages the model speaks.</summary>
    internal static string CaseFold(string text)
    {
        StringBuilder result = new(text.Length);
        foreach (char c in text)
        {
            switch (c)
            {
                case 'ß':
                case 'ẞ':
                    result.Append("ss");
                    break;
                case 'ς':
                    result.Append('σ');
                    break;
                case 'ſ':
                    result.Append('s');
                    break;
                default:
                    result.Append(char.ToLowerInvariant(c));
                    break;
            }
        }
        return result.ToString();
    }
}
