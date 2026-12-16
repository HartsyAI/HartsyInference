using System.Text;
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
/// <para>The tokenizer files' <c>Precompiled</c> normalizer is a SentencePiece character map; for text already in NFKC it only adds the word-start mark
/// and turns spaces into it, which is done here directly.</para></summary>
public sealed class CohereAsrAlignmentTokenizer
{
    private const string WordStart = "▁";

    // The alignment tokenizer's Replace normalizers, as .NET patterns (the file's Rust patterns use set intersection, which .NET writes as subtraction).
    private static readonly Regex Whitespace = new(@"[\s\x1C-\x1F]+", RegexOptions.Compiled | RegexOptions.CultureInvariant);
    private static readonly Regex ArabicDecimal = new(@"(?<=[\p{Nd}\p{No}])٫(?=[\p{Nd}\p{No}])", RegexOptions.Compiled | RegexOptions.CultureInvariant);
    private static readonly Regex Punctuation = new(@"[\p{C}\p{P}\p{S}-[.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly SentencePieceBpeTokenizer _alignment;
    private readonly SentencePieceBpeTokenizer _text;

    /// <summary>The blank of the CTC head: the alignment vocabulary's word-start piece.</summary>
    public int BlankId { get; }

    private CohereAsrAlignmentTokenizer(SentencePieceBpeTokenizer alignment, SentencePieceBpeTokenizer text)
    {
        _alignment = alignment;
        _text = text;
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
        return new CohereAsrAlignmentTokenizer(SentencePieceBpeTokenizer.FromFile(alignmentPath, options), SentencePieceBpeTokenizer.FromFile(textPath, options));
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
        string text = CaseFold(word.Normalize(NormalizationForm.FormKC));
        text = Whitespace.Replace(text, " ");
        text = ArabicDecimal.Replace(text, ".");
        text = Punctuation.Replace(text, string.Empty).Trim(' ');
        if (text.Length == 0)
        {
            return [];
        }
        string prepared = WordStart + string.Join(WordStart, text.Split(' ', StringSplitOptions.RemoveEmptyEntries));
        return [.. _alignment.EncodeOrdinary(prepared).Where(id => id != BlankId)];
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
