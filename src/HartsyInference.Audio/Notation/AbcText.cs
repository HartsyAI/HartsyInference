namespace HartsyInference.Audio.Notation;

/// <summary>Text rules copied from Python's <c>str</c> so a score splits into the same lines as the reference reads.</summary>
internal static class AbcText
{
    /// <summary>One line of a text: where its content starts, how long it is, and how long its line break is.</summary>
    internal readonly record struct LineSpan(int Start, int Length, int BreakLength);

    /// <summary>Python's <c>str.isspace</c> for one UTF-16 unit. It is not <c>char.IsWhiteSpace</c>: it also holds U+001C to U+001F.</summary>
    internal static bool IsSpace(char c) => c is ' ' or '\t' or '\n' or '\v' or '\f' or '\r' or (>= '\x1c' and <= '\x1f')
        or '\x85' or '\xa0' or '\u1680' or (>= '\u2000' and <= '\u200a') or '\u2028' or '\u2029' or '\u202f' or '\u205f' or '\u3000';

    /// <summary>Python's <c>str.splitlines</c>: it breaks on CR, LF, CRLF, VT, FF, FS, GS, RS, NEL, LS and PS.</summary>
    internal static List<LineSpan> SplitLines(string text)
    {
        List<LineSpan> lines = [];
        int start = 0;
        int index = 0;
        while (index < text.Length)
        {
            char c = text[index];
            bool isBreak = c is '\n' or '\r' or '\v' or '\f' or (>= '\x1c' and <= '\x1e') or '\x85' or '\u2028' or '\u2029';
            if (!isBreak)
            {
                index++;
                continue;
            }
            int breakLength = c == '\r' && index + 1 < text.Length && text[index + 1] == '\n' ? 2 : 1;
            lines.Add(new LineSpan(start, index - start, breakLength));
            index += breakLength;
            start = index;
        }
        if (start < text.Length)
        {
            lines.Add(new LineSpan(start, text.Length - start, 0));
        }
        return lines;
    }

    /// <summary>The bounds of <paramref name="text"/>[start..end) without leading and trailing <see cref="IsSpace"/> characters.</summary>
    internal static (int Start, int End) Trim(string text, int start, int end)
    {
        while (start < end && IsSpace(text[start])) start++;
        while (end > start && IsSpace(text[end - 1])) end--;
        return (start, end);
    }
}
