using System.Net;
using System.Text;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>The prompt cleaning open_clip and the Wan family's umT5 tokenizer share: <c>ftfy.fix_text</c>, <c>html.unescape</c> twice, strip, and
/// every run of whitespace to one space. Full-width forms become ASCII, so Wan's Chinese negative prompt gets other token ids without it.</summary>
/// <remarks>Not reproduced: ftfy's encoding repair (mojibake), its removal of terminal escapes, and its half-width katakana widening. Every
/// other default ftfy fix is.</remarks>
public static class PromptTextCleaner
{
    private const string Cp1252C1 =
        "\u20AC\u0081\u201A\u0192\u201E\u2026\u2020\u2021\u02C6\u2030\u0160\u2039\u0152\u008D\u017D\u008F"
        + "\u0090\u2018\u2019\u201C\u201D\u2022\u2013\u2014\u02DC\u2122\u0161\u203A\u0153\u009D\u017E\u0178";

    private static readonly Dictionary<char, string> LatinLigatures = new()
    {
        ['\uFB00'] = "ff", ['\uFB01'] = "fi", ['\uFB02'] = "fl", ['\uFB03'] = "ffi", ['\uFB04'] = "ffl",
        ['\uFB05'] = "st", ['\uFB06'] = "st", ['\u0132'] = "IJ", ['\u0133'] = "ij", ['\u0149'] = "\u02BCn",
        ['\u01C7'] = "LJ", ['\u01C8'] = "Lj", ['\u01C9'] = "lj", ['\u01CA'] = "NJ", ['\u01CB'] = "Nj", ['\u01CC'] = "nj",
        ['\u01F1'] = "DZ", ['\u01F2'] = "Dz", ['\u01F3'] = "dz",
    };

    /// <summary>The cleaned prompt.</summary>
    public static string Clean(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return WhitespaceClean(BasicClean(text));
    }

    private static string BasicClean(string text)
    {
        StringBuilder fixedText = new();
        int pos = 0;
        while (pos < text.Length)
        {
            int end = text.IndexOf('\n', pos) + 1;
            if (end == 0)
            {
                end = text.Length;
            }

            fixedText.Append(FtfyFixSegment(text.Substring(pos, end - pos)));
            pos = end;
        }

        string unescaped = WebUtility.HtmlDecode(WebUtility.HtmlDecode(fixedText.ToString()));
        return unescaped.Trim(PythonWhitespace);
    }

    private static string FtfyFixSegment(string segment)
    {
        if (!segment.Contains('<'))
        {
            segment = WebUtility.HtmlDecode(segment);
        }

        segment = FixC1Controls(segment);
        StringBuilder sb = new(segment.Length);
        for (int i = 0; i < segment.Length; i++)
        {
            char c = segment[i];
            if (c == '\r')
            {
                sb.Append('\n');
                if (i + 1 < segment.Length && segment[i + 1] == '\n')
                {
                    i++;
                }
            }
            else if (c is '\u2028' or '\u2029')
            {
                sb.Append('\n');
            }
            else if (LatinLigatures.TryGetValue(c, out string? replacement))
            {
                sb.Append(replacement);
            }
            else if (c is >= '\uFF01' and <= '\uFF5E')
            {
                sb.Append((char)(c - 0xFEE0));
            }
            else if (c == '\u3000')
            {
                sb.Append(' ');
            }
            else if (c is '\u2018' or '\u2019' or '\u201A' or '\u201B' or '\u2032' or '\u2035')
            {
                sb.Append('\'');
            }
            else if (c is '\u201C' or '\u201D' or '\u201E' or '\u201F' or '\u2033' or '\u2036')
            {
                sb.Append('"');
            }
            else if (!IsFtfyControl(c))
            {
                sb.Append(c);
            }
        }

        return sb.ToString().Normalize(NormalizationForm.FormC);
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
            or '\uFEFF' or (>= '\uFFF9' and <= '\uFFFB');

    private static readonly char[] PythonWhitespace = BuildPythonWhitespace();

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

    private static string WhitespaceClean(string text) =>
        string.Join(' ', text.Split(PythonWhitespace, StringSplitOptions.RemoveEmptyEntries));
}
