using System.Globalization;
using System.Text;

namespace HartsyInference.Audio.Text;

/// <summary>Which writing system a character or a text belongs to, for the code that decides where words and chunks of a transcript are cut and joined:
/// the one owner of the Han, kana and "written without spaces" ranges, so the speech models and <see cref="TranscriptJoiner"/> cannot disagree about them.</summary>
public static class WritingScripts
{
    /// <summary>Whether <paramref name="code"/> is a Han (CJK ideograph) code point: the unified blocks, extensions A to E and the compatibility ideographs.</summary>
    public static bool IsHan(int code) =>
        code is >= 0x4E00 and <= 0x9FFF or >= 0x3400 and <= 0x4DBF or >= 0x20000 and <= 0x2A6DF or >= 0x2A700 and <= 0x2B73F
            or >= 0x2B740 and <= 0x2B81F or >= 0x2B820 and <= 0x2CEAF or >= 0xF900 and <= 0xFAFF;

    /// <summary>Whether <paramref name="code"/> is Han, the compatibility ideograph supplement, Hiragana, Katakana (phonetic extensions and half-width included).</summary>
    public static bool IsChineseOrJapaneseCharacter(int code) =>
        IsHan(code) || code is >= 0x2F800 and <= 0x2FA1F or >= 0x3040 and <= 0x30FF or >= 0x31F0 and <= 0x31FF or >= 0xFF66 and <= 0xFF9F;

    /// <summary>Whether <paramref name="rune"/> belongs to a script whose words are not separated by spaces: Chinese and Japanese, and Thai, Lao, Myanmar and Khmer.</summary>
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

    /// <summary>Whether a language code names Chinese or Japanese, written without spaces between words, so its words are cut by character.</summary>
    public static bool IsNoSpaceLanguage(string language)
    {
        ArgumentNullException.ThrowIfNull(language);
        string code = language.Trim().ToLowerInvariant();
        return code.StartsWith("ja", StringComparison.Ordinal) || code.StartsWith("zh", StringComparison.Ordinal);
    }

    /// <summary>Whether more than half of the letters of <paramref name="text"/> are Chinese characters or kana: how a transcript whose language is not known says
    /// how its words are cut and its chunks joined. False for a text with no letters.</summary>
    public static bool IsChineseOrJapanese(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        int letters = 0, han = 0;
        foreach (Rune rune in text.EnumerateRunes())
        {
            if (Rune.GetUnicodeCategory(rune) is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
                or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter)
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
}
