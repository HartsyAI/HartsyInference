using System.Text;
using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Notation;

/// <summary>The words a score-rendering model is sent for an instrumental song: the style that asks for no voice, the lyrics that are only the section
/// tags of the score, and the words for the pass that plans the score first.</summary>
/// <remarks>Ported from the YuE2 reference's <c>instrumental/scripts/instrumental.py</c> (<c>prepare</c>, <c>lyric_tags</c>, <c>plan_with_model</c>, <c>validate_score</c>;
/// Apache-2.0), with Python's string rules for stripping, line breaks and <c>title()</c> so the same score gives the same lyrics.</remarks>
public static partial class AbcInstrumentalPrompt
{
    /// <summary>The style the planning pass is given when the caller has none.</summary>
    public const string PlanningStyleDefault = "Instrumental, warm lyrical acoustic piano, no vocals, no singing, no choir";

    /// <summary>The style the render is given when the caller has none; <see cref="Style"/> adds the words that ask for no voice.</summary>
    public const string StyleDefault = "Expressive instrumental music";

    /// <summary>The section tags the planning pass is given when the caller has none.</summary>
    public const string PlanningLyricsDefault = "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n";

    private static readonly string[] NoVoiceWords = ["no vocals", "no singing", "no choir", "no spoken words"];

    /// <summary>The style of an instrumental render: the caller's style (or <see cref="StyleDefault"/>) without a trailing dot or comma, <c>Instrumental, </c> in front
    /// unless it starts with the word, then each of "no vocals", "no singing", "no choir" and "no spoken words" that it does not hold, and a full stop.</summary>
    public static string Style(string? style)
    {
        string text = string.IsNullOrWhiteSpace(style) ? StyleDefault : style;
        text = Strip(text).TrimEnd('.', ',');
        if (!StartsWithInstrumental().IsMatch(text)) text = "Instrumental, " + text;
        foreach (string word in NoVoiceWords)
        {
            if (!text.ToLowerInvariant().Contains(word, StringComparison.Ordinal)) text += ", " + word;
        }
        return text + ".";
    }

    /// <summary>The style of the pass that plans the score: the caller's own, or <see cref="PlanningStyleDefault"/>. Unlike <see cref="Style"/> it adds nothing.</summary>
    public static string PlanningStyle(string? style) => string.IsNullOrWhiteSpace(style) ? PlanningStyleDefault : style;

    /// <summary>The lyrics of an instrumental render: one <c>[Title]</c> tag per section comment of the score, a blank line between them and a newline at the end;
    /// empty when the score has no section comments.</summary>
    public static string LyricTags(string abc)
    {
        ArgumentNullException.ThrowIfNull(abc);
        StringBuilder tags = new();
        foreach (string label in Labels(abc))
        {
            if (tags.Length > 0) tags.Append("\n\n");
            tags.Append('[').Append(Title(label)).Append(']');
        }
        if (tags.Length > 0) tags.Append('\n');
        return tags.ToString();
    }

    /// <summary>The lyrics of the pass that plans the score: the section tags the caller wrote, in order, or <see cref="PlanningLyricsDefault"/> when it wrote none.
    /// Sung words are left out of both.</summary>
    public static string PlanningLyrics(string? lyrics)
    {
        List<string> tags = [];
        foreach (string line in Lines(lyrics))
        {
            if (IsTag(line)) tags.Add(line);
        }
        return tags.Count == 0 ? PlanningLyricsDefault : string.Join("\n\n", tags) + "\n";
    }

    /// <summary>Whether <paramref name="lyrics"/> holds anything but section tags and blank lines, that is, words someone would sing.</summary>
    public static bool HasSungWords(string? lyrics)
    {
        foreach (string line in Lines(lyrics))
        {
            if (!IsTag(line)) return true;
        }
        return false;
    }

    /// <summary>What is wrong with the section comments of <paramref name="abc"/> for a render, or null: a label outside <see cref="AbcSectionLabels.Known"/>, or the
    /// same label twice in a row. The reference refuses both.</summary>
    public static string? SectionProblem(string abc)
    {
        ArgumentNullException.ThrowIfNull(abc);
        string? previous = null;
        foreach (string label in Labels(abc))
        {
            if (!AbcSectionLabels.IsKnown(label))
            {
                return $"The section label '{label}' is not one of {AbcSectionLabels.Text}.";
            }
            if (label == previous)
            {
                return $"The section label '{label}' is written twice in a row.";
            }
            previous = label;
        }
        return null;
    }

    /// <summary>The text after "% " on every line that starts with it, as the reference reads the labels of a score.</summary>
    private static IEnumerable<string> Labels(string abc)
    {
        foreach (AbcText.LineSpan span in AbcText.SplitLines(abc))
        {
            if (span.Length >= 2 && abc[span.Start] == '%' && abc[span.Start + 1] == ' ')
            {
                yield return abc.Substring(span.Start + 2, span.Length - 2);
            }
        }
    }

    /// <summary>The stripped, non-blank lines of a text.</summary>
    private static IEnumerable<string> Lines(string? text)
    {
        if (text is null) yield break;
        foreach (AbcText.LineSpan span in AbcText.SplitLines(text))
        {
            string line = Strip(text.Substring(span.Start, span.Length));
            if (line.Length > 0) yield return line;
        }
    }

    private static bool IsTag(string strippedLine) => strippedLine.Length >= 2 && strippedLine[0] == '[' && strippedLine[^1] == ']';

    /// <summary>Python's <c>str.strip()</c>.</summary>
    private static string Strip(string text)
    {
        (int start, int end) = AbcText.Trim(text, 0, text.Length);
        return text[start..end];
    }

    /// <summary>Python's <c>str.title()</c>: the first cased letter of each run of cased letters in upper case, the rest in lower case.</summary>
    private static string Title(string text)
    {
        StringBuilder result = new(text.Length);
        bool previousCased = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            bool cased = IsCased(c);
            if (!cased) result.Append(c);
            else if (!previousCased) result.Append(TitleCase(c));
            // A capital sigma at the end of a word is the final sigma, as in Python's str.lower().
            else if (c == '\u03A3' && !(i + 1 < text.Length && IsCased(text[i + 1]))) result.Append('\u03C2');
            else result.Append(char.ToLowerInvariant(c));
            previousCased = cased;
        }
        return result.ToString();
    }

    private static bool IsCased(char c)
        => char.IsUpper(c) || char.IsLower(c) || char.GetUnicodeCategory(c) == System.Globalization.UnicodeCategory.TitlecaseLetter;

    private static string TitleCase(char c) => c switch
    {
        '\u01C4' or '\u01C5' or '\u01C6' => "\u01C5",
        '\u01C7' or '\u01C8' or '\u01C9' => "\u01C8",
        '\u01CA' or '\u01CB' or '\u01CC' => "\u01CB",
        '\u01F1' or '\u01F2' or '\u01F3' => "\u01F2",
        // The letters whose titlecase form is more than one character (Unicode SpecialCasing), as Python's title() writes them.
        '\u00DF' => "Ss",
        '\u0149' => "\u02BCN",
        '\u01F0' => "J\u030C",
        '\u0587' => "\u0535\u0582",
        '\u1E96' => "H\u0331",
        '\u1E97' => "T\u0308",
        '\u1E98' => "W\u030A",
        '\u1E99' => "Y\u030A",
        '\u1E9A' => "A\u02BE",
        '\uFB00' => "Ff",
        '\uFB01' => "Fi",
        '\uFB02' => "Fl",
        '\uFB03' => "Ffi",
        '\uFB04' => "Ffl",
        '\uFB05' or '\uFB06' => "St",
        _ => char.ToUpperInvariant(c).ToString(),
    };

    [GeneratedRegex(@"^instrumental\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex StartsWithInstrumental();
}
