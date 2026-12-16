using System.Globalization;
using System.Text;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Python's <c>str.lower()</c> for text front ends that lowercase before tokenizing. .NET's invariant
/// lowercasing is the simple one-to-one mapping; Python applies the full mapping, so U+0130 (İ) becomes "i" plus
/// U+0307 rather than staying as it is, and a capital sigma that ends a word becomes final sigma (ς).</summary>
public static class PythonCase
{
    private const int CapitalDottedI = 0x0130;
    private const int CapitalSigma = 0x03A3;
    private const string DottedILower = "i̇";
    private const char SmallSigma = 'σ';
    private const char FinalSigma = 'ς';

    /// <summary>Returns <paramref name="text"/> lowercased as Python 3's <c>str.lower()</c> does. A lone surrogate,
    /// which a Python string can hold, is kept as it is.</summary>
    public static string Lower(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        StringBuilder result = new(text.Length);
        int index = 0;
        while (index < text.Length)
        {
            if (!Rune.TryGetRuneAt(text, index, out Rune rune))
            {
                result.Append(text[index]);
                index++;
                continue;
            }
            if (rune.Value == CapitalDottedI)
            {
                result.Append(DottedILower);
            }
            else if (rune.Value == CapitalSigma)
            {
                result.Append(IsFinalSigma(text, index) ? FinalSigma : SmallSigma);
            }
            else
            {
                result.Append(Rune.ToLowerInvariant(rune).ToString());
            }
            index += rune.Utf16SequenceLength;
        }
        return result.ToString();
    }

    /// <summary>Unicode's Final_Sigma condition as CPython tests it: a cased letter before the sigma and none after,
    /// skipping case-ignorable characters on both sides.</summary>
    private static bool IsFinalSigma(string text, int index)
    {
        int before = index;
        bool casedBefore = false;
        while (before > 0)
        {
            // A lone surrogate is neither cased nor case-ignorable, so it ends the search like any other letter.
            if (!Rune.TryGetRuneAt(text, PreviousStart(text, before), out Rune previous))
            {
                return false;
            }
            before -= previous.Utf16SequenceLength;
            if (IsCaseIgnorable(previous))
            {
                continue;
            }
            casedBefore = IsCased(previous);
            break;
        }
        if (!casedBefore)
        {
            return false;
        }
        int after = index + 1;
        while (after < text.Length)
        {
            if (!Rune.TryGetRuneAt(text, after, out Rune next))
            {
                return true;
            }
            after += next.Utf16SequenceLength;
            if (IsCaseIgnorable(next))
            {
                continue;
            }
            return !IsCased(next);
        }
        return true;
    }

    private static int PreviousStart(string text, int end) =>
        end >= 2 && char.IsLowSurrogate(text[end - 1]) && char.IsHighSurrogate(text[end - 2]) ? end - 2 : end - 1;

    private static bool IsCased(Rune rune) => Rune.GetUnicodeCategory(rune) is UnicodeCategory.UppercaseLetter
        or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter;

    // Case_Ignorable is these categories plus the word-break MidLetter, MidNumLet and Single_Quote characters.
    private static bool IsCaseIgnorable(Rune rune) => Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark
        or UnicodeCategory.EnclosingMark or UnicodeCategory.Format or UnicodeCategory.ModifierLetter
        or UnicodeCategory.ModifierSymbol
        || rune.Value is '\'' or '.' or ':' or 0x00B7 or 0x0387 or 0x05F4 or 0x2018 or 0x2019 or 0x2024 or 0x2027
            or 0xFE13 or 0xFE52 or 0xFE55 or 0xFF07 or 0xFF0E or 0xFF1A;
}
