using System.Net;
using System.Text;
using System.Text.RegularExpressions;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>The prompt cleaning that Python text encoders run before tokenizing: <c>ftfy.fix_text</c>, HTML unescape and
/// whitespace collapse, in the forms open_clip and diffusers-style pipelines write them.</summary>
/// <remarks><para>The ftfy part follows <c>ftfy.fix_text</c> 6.x with its default options, step for step and
/// repeated until the text stops changing: HTML entities (only in a line without <c>&lt;</c>), C1 control characters
/// read as Windows-1252, ftfy's Latin ligature table, NFKC of U+FF01..U+FFEF and the ideographic space, curly quotes
/// (U+02BC and U+2018..U+201F; primes stay), line breaks (<c>\r\n</c>, <c>\r</c>, U+0085, U+2028, U+2029 to
/// <c>\n</c>), lone surrogates to U+FFFD, terminal escape sequences, ftfy's control characters, and NFC.</para>
/// <para>It does not cover: mojibake repair (for example <c>cafÃ©</c>), and the entities where .NET's
/// <see cref="WebUtility.HtmlDecode"/> differs from Python's <c>html.unescape</c> and ftfy's own table: HTML5-only
/// names, names without a closing semicolon (<c>&amp;quot</c>, <c>&amp;#39</c>, <c>&amp;notit;</c>) and upper-case
/// names (<c>&amp;EACUTE;</c>).</para></remarks>
public static class PythonTextClean
{
    private const string Cp1252C1 =
        "\u20AC\u0081\u201A\u0192\u201E\u2026\u2020\u2021\u02C6\u2030\u0160\u2039\u0152\u008D\u017D\u008F"
        + "\u0090\u2018\u2019\u201C\u201D\u2022\u2013\u2014\u02DC\u2122\u0161\u203A\u0153\u009D\u017E\u0178";

    // ftfy's LIGATURES table: each character to its NFKC form.
    private static readonly Dictionary<char, string> LatinLigatures = new()
    {
        ['\uFB00'] = "ff", ['\uFB01'] = "fi", ['\uFB02'] = "fl", ['\uFB03'] = "ffi", ['\uFB04'] = "ffl",
        ['\uFB05'] = "\u017Ft", ['\uFB06'] = "st", ['\u0132'] = "IJ", ['\u0133'] = "ij", ['\u0149'] = "\u02BCn",
        ['\u01C4'] = "D\u017D", ['\u01C5'] = "D\u017E", ['\u01C6'] = "d\u017E",
        ['\u01C7'] = "LJ", ['\u01C8'] = "Lj", ['\u01C9'] = "lj", ['\u01CA'] = "NJ", ['\u01CB'] = "Nj", ['\u01CC'] = "nj",
        ['\u01F1'] = "DZ", ['\u01F2'] = "Dz", ['\u01F3'] = "dz",
    };

    // ftfy's remove_terminal_escapes pattern.
    private static readonly Regex TerminalEscapes = new(@"\x1B\[((?:\d|;)*)([a-zA-Z])",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    // Python's str.split() and str.strip() also treat the ASCII file/group/record/unit separators as whitespace,
    // which .NET does not.
    private static readonly char[] PythonWhitespace = BuildPythonWhitespace();

    /// <summary>The common Python <c>prompt_clean</c>: <see cref="BasicClean"/>, then
    /// <see cref="CollapseWhitespace"/>.</summary>
    public static string PromptClean(string text) => CollapseWhitespace(BasicClean(text));

    /// <summary><c>basic_clean</c>: the ftfy subset (see the remarks), HTML unescape twice, then strip.</summary>
    public static string BasicClean(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        string unescaped = WebUtility.HtmlDecode(WebUtility.HtmlDecode(FixText(text)));
        return unescaped.Trim(PythonWhitespace);
    }

    /// <summary>The ftfy subset alone, applied line by line as ftfy does.</summary>
    public static string FixText(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        StringBuilder fixedText = new(text.Length);
        int pos = 0;
        while (pos < text.Length)
        {
            int end = text.IndexOf('\n', pos) + 1;
            if (end == 0)
            {
                end = text.Length;
            }

            fixedText.Append(FixLine(text.Substring(pos, end - pos)));
            pos = end;
        }

        return fixedText.ToString();
    }

    /// <summary>Python's <c>' '.join(text.split())</c>: every run of whitespace becomes one space, with none at either
    /// end. Equal to <c>re.sub(r'\s+', ' ', text).strip()</c> except on U+001C..U+001F, which the ftfy step has
    /// already removed wherever both are used.</summary>
    public static string CollapseWhitespace(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return string.Join(' ', text.Split(PythonWhitespace, StringSplitOptions.RemoveEmptyEntries));
    }

    private static string FixLine(string segment)
    {
        // ftfy repeats its fixes until the text stops changing; HTML is left alone in a line that has a '<'.
        bool unescapeHtml = !segment.Contains('<');
        while (true)
        {
            string before = segment;
            if (unescapeHtml)
            {
                segment = WebUtility.HtmlDecode(segment);
            }

            segment = FixC1Controls(segment);
            segment = FixCharacters(segment);
            segment = TerminalEscapes.Replace(segment, "");
            segment = RemoveControls(segment);
            segment = NormalizeNfc(segment);
            if (segment == before)
            {
                return segment;
            }
        }
    }

    // fix_latin_ligatures, fix_character_width, uncurl_quotes, fix_line_breaks and fix_surrogates, in ftfy's order.
    private static string FixCharacters(string segment)
    {
        StringBuilder sb = new(segment.Length);
        for (int i = 0; i < segment.Length; i++)
        {
            char c = segment[i];
            if (char.IsHighSurrogate(c) && i + 1 < segment.Length && char.IsLowSurrogate(segment[i + 1]))
            {
                sb.Append(c).Append(segment[i + 1]);
                i++;
                continue;
            }

            if (char.IsSurrogate(c))
            {
                sb.Append('\uFFFD');
                continue;
            }

            if (c == '\r')
            {
                sb.Append('\n');
                if (i + 1 < segment.Length && segment[i + 1] == '\n')
                {
                    i++;
                }

                continue;
            }

            if (c is '\u2028' or '\u2029' or '\u0085')
            {
                sb.Append('\n');
                continue;
            }

            string replaced = LatinLigatures.TryGetValue(c, out string? ligature) ? ligature
                : c is >= '\uFF01' and <= '\uFFEF' ? c.ToString().Normalize(NormalizationForm.FormKC)
                : c == '\u3000' ? " "
                : c.ToString();
            foreach (char r in replaced)
            {
                sb.Append(r switch
                {
                    '\u02BC' or (>= '\u2018' and <= '\u201B') => '\'',
                    >= '\u201C' and <= '\u201F' => '"',
                    _ => r,
                });
            }
        }

        return sb.ToString();
    }

    private static string RemoveControls(string text)
    {
        StringBuilder sb = new(text.Length);
        foreach (char c in text)
        {
            if (!IsFtfyControl(c))
            {
                sb.Append(c);
            }
        }

        return sb.ToString();
    }

    // Python normalises any string; .NET refuses one with a noncharacter such as U+FFFE, so those stay as they are
    // and the text between them is normalised.
    private static string NormalizeNfc(string text)
    {
        try
        {
            return text.Normalize(NormalizationForm.FormC);
        }
        catch (ArgumentException)
        {
            StringBuilder sb = new(text.Length);
            int runStart = 0;
            for (int i = 0; i <= text.Length; i++)
            {
                if (i < text.Length && !IsNoncharacter(text, i))
                {
                    continue;
                }

                sb.Append(text.AsSpan(runStart, i - runStart).ToString().Normalize(NormalizationForm.FormC));
                if (i < text.Length)
                {
                    sb.Append(text[i]);
                }

                runStart = i + 1;
            }

            return sb.ToString();
        }
    }

    private static bool IsNoncharacter(string text, int index)
    {
        char c = text[index];
        return c is >= '\uFDD0' and <= '\uFDEF' or '\uFFFE' or '\uFFFF';
    }

    private static string FixC1Controls(string text)
    {
        if (!text.Any(c => c is >= '\u0080' and <= '\u009F'))
        {
            return text;
        }

        StringBuilder sb = new(text.Length);
        foreach (char c in text)
        {
            sb.Append(c is >= '\u0080' and <= '\u009F' ? Cp1252C1[c - 0x80] : c);
        }

        return sb.ToString();
    }

    private static bool IsFtfyControl(char c) =>
        c is <= '\u0008' or '\u000B' or (>= '\u000E' and <= '\u001F') or '\u007F' or (>= '\u206A' and <= '\u206F')
            or '\uFEFF' or (>= '\uFFF9' and <= '\uFFFC');

    private static char[] BuildPythonWhitespace()
    {
        List<char> list = [];
        for (int c = 0; c < 0x10000; c++)
        {
            if (char.IsWhiteSpace((char)c) || c is >= 0x1C and <= 0x1F)
            {
                list.Add((char)c);
            }
        }

        return [.. list];
    }
}
