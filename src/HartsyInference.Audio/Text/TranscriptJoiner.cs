using System.Text;

namespace HartsyInference.Audio.Text;

/// <summary>Joins the texts of consecutive transcript pieces (long-form windows, phrase segments, speaker spans) with the separator their script
/// wants. One rule serves every speech-to-text model, chosen by the characters on either side of the join and not by a language code, so a model that reports no
/// language still joins correctly. The space is dropped only when both sides are in such scripts; a join between a Latin word and Japanese text keeps
/// the space the plain join always gave it, so nothing changes outside the scripts that needed the rule.
///
/// <para>Scripts written without spaces between words take no separator: Han, Hiragana, Katakana, the CJK symbols and full-width forms, Hangul is
/// not among them (Korean spaces its words), and neither are Latin, Cyrillic, Greek, Arabic or Hebrew. Thai, Lao, Khmer and Myanmar also run words
/// together; they are in the set, so a window cut inside a sentence is not given a space inside a word run. (Thai puts a space between sentences; a cut
/// at a sentence end loses it, which reads as a style difference, never as a wrong word.) The pieces' own leading and trailing white space is
/// removed first; a piece that is empty is skipped.</para></summary>
public static class TranscriptJoiner
{
    /// <summary>The pieces joined, trimmed.</summary>
    public static string Join(IEnumerable<string> pieces)
    {
        ArgumentNullException.ThrowIfNull(pieces);
        StringBuilder result = new();
        string previous = string.Empty;
        foreach (string piece in pieces)
        {
            string text = piece.Trim();
            if (text.Length == 0)
            {
                continue;
            }
            if (NeedsSpace(previous, text))
            {
                result.Append(' ');
            }
            result.Append(text);
            previous = text;
        }
        return result.ToString();
    }

    /// <summary>Whether a space belongs between text ending in <paramref name="before"/> and text starting with <paramref name="after"/>.</summary>
    public static bool NeedsSpace(string before, string after)
    {
        if (before.Length == 0 || after.Length == 0)
        {
            return false;
        }
        Rune last = LastRune(before);
        Rune first = Rune.GetRuneAt(after, 0);
        return !(WritesWithoutSpaces(last) && WritesWithoutSpaces(first));
    }

    /// <summary>Whether <paramref name="rune"/> belongs to a script whose words are not separated by spaces.</summary>
    public static bool WritesWithoutSpaces(Rune rune)
    {
        int code = rune.Value;
        return code is >= 0x2E80 and <= 0x303F       // CJK radicals, Kangxi, ideographic punctuation
            or >= 0x3040 and <= 0x30FF               // Hiragana, Katakana
            or >= 0x31F0 and <= 0x31FF               // Katakana phonetic extensions
            or >= 0x3400 and <= 0x4DBF               // CJK extension A
            or >= 0x4E00 and <= 0x9FFF               // CJK unified ideographs
            or >= 0xF900 and <= 0xFAFF               // CJK compatibility ideographs
            or >= 0xFF00 and <= 0xFF65               // full-width forms, up to the half-width ideographic stop
            or >= 0xFF66 and <= 0xFF9F               // half-width Katakana
            or >= 0x20000 and <= 0x3134F             // CJK extensions B to G
            or >= 0x0E00 and <= 0x0E7F               // Thai
            or >= 0x0E80 and <= 0x0EFF               // Lao
            or >= 0x1000 and <= 0x109F               // Myanmar
            or >= 0x1780 and <= 0x17FF               // Khmer
            or >= 0x19E0 and <= 0x19FF;              // Khmer symbols
    }

    private static Rune LastRune(string text)
    {
        int index = text.Length - 1;
        if (index > 0 && char.IsLowSurrogate(text[index]) && char.IsHighSurrogate(text[index - 1]))
        {
            index--;
        }
        return Rune.GetRuneAt(text, index);
    }
}
