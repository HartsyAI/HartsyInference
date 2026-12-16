using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The plan the ACE Music V1 Flash language model writes before the music: <c>&lt;think&gt;</c>, one YAML mapping of text fields, <c>&lt;/think&gt;</c>. Only the YAML the
/// model was trained to write is read (PyYAML's dump of a flat mapping: plain, single-quoted and double-quoted scalars, folded over indented lines); anything else is a
/// malformed plan, which the caller samples again, as upstream does when PyYAML refuses one.</summary>
/// <remarks>The field order, the cut at a given field and the placeholder captions follow <c>acemusic/lm/stages.py</c> and <c>contract.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public sealed partial class AceFlashPlan
{
    private const string Open = "<think>", Close = "</think>";

    /// <summary>The fields in the order the model writes them.</summary>
    internal static readonly string[] FieldOrder = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"];

    private readonly List<Field> _fields;

    private AceFlashPlan(string text, List<Field> fields)
    {
        Text = text;
        _fields = fields;
    }

    /// <summary>The plan as written, from <c>&lt;think&gt;</c> to <c>&lt;/think&gt;</c>.</summary>
    public string Text { get; }

    /// <summary>The model's description of the song; null when the plan has none.</summary>
    public string? Caption
    {
        get
        {
            Field? written = Find("caption");
            if (written is null || !written.IsText) return null;
            string text = written.Value.Trim();
            return text.Length == 0 || text.ToLowerInvariant() is "n/a" or "none" or "null" ? null : text;
        }
    }

    public string? Bpm => Value("bpm");

    public string? KeyScale => Value("keyscale");

    public string? TimeSignature => Value("timesignature");

    public string? Language => Value("language");

    /// <summary>The planned length in seconds.</summary>
    /// <exception cref="FormatException">The plan has no finite number there.</exception>
    public double Duration => double.TryParse(Value("duration"), NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds) && double.IsFinite(seconds)
        ? seconds
        : throw new FormatException("The plan's duration is not a finite number.");

    /// <summary>Cuts <paramref name="written"/> after the first <c>&lt;/think&gt;</c>; null when the plan was not closed.</summary>
    internal static string? Closed(string written)
    {
        int end = written.IndexOf(Close, StringComparison.Ordinal);
        return end < 0 ? null : written[..(end + Close.Length)];
    }

    /// <summary>Reads a closed plan.</summary>
    /// <exception cref="FormatException">The text between the marks is not a flat mapping of text fields.</exception>
    public static AceFlashPlan Parse(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        int start = text.IndexOf(Open, StringComparison.Ordinal);
        int end = text.IndexOf(Close, StringComparison.Ordinal);
        if (start < 0 || end < start + Open.Length) throw new FormatException("The plan has no <think> section.");
        Reader reader = new(text, start + Open.Length, end);
        List<Field> fields = reader.ReadMapping();
        if (fields.Count == 0) throw new FormatException("The plan is empty.");
        return new AceFlashPlan(text, fields);
    }

    /// <summary>The plan with its length replaced, or added when it has none.</summary>
    public AceFlashPlan WithDuration(double seconds) => With("duration", FormatNumber(seconds));

    /// <summary>A number as the plan writes it: up to 15 significant digits, no trailing zeros.</summary>
    internal static string FormatNumber(double value) => value.ToString("G15", CultureInfo.InvariantCulture);

    /// <summary>A language code as the plan writes it: <c>no</c> is quoted, or YAML would read it as false.</summary>
    internal static string FormatLanguage(string code) => IsTextScalar(code) ? code : $"'{code}'";

    /// <summary>True when the plan can be read again with <paramref name="value"/> written as it is on the line of <paramref name="key"/>.</summary>
    internal static bool Holds(string key, string value)
    {
        try
        {
            return Parse($"{Open}\n{key}: {value}\n{Close}").Value(key) is not null;
        }
        catch (FormatException)
        {
            return false;
        }
    }

    /// <summary>Where the plan <paramref name="written"/> so far departs from the <paramref name="given"/> field values: the plan cut at the first given field that is missing
    /// or written differently, with that field written as given, for the model to go on from. Null when every given field reads as given.</summary>
    internal static string? PrefixWithGiven(string written, IReadOnlyDictionary<string, string> given)
    {
        List<(int Start, string Key, string Value)> fields = [];
        foreach (Match m in FieldLine().Matches(written)) fields.Add((m.Index, m.Groups[1].Value, m.Groups[2].Value.Trim()));
        for (int k = 0; k < FieldOrder.Length; k++)
        {
            string key = FieldOrder[k];
            if (!given.TryGetValue(key, out string? value)) continue;
            int found = fields.FindIndex(f => f.Key == key);
            if (found >= 0 && fields[found].Value == value) continue;
            int cut;
            if (found >= 0)
            {
                cut = fields[found].Start;
            }
            else
            {
                // A missing field goes before the first field that follows it in the plan.
                cut = written.IndexOf(Close, StringComparison.Ordinal);
                if (cut < 0) cut = written.Length;
                foreach ((int at, string other, _) in fields)
                {
                    if (Array.IndexOf(FieldOrder, other) > k) cut = Math.Min(cut, at);
                }
            }
            return $"{written[..cut]}{key}: {value}\n";
        }
        return null;
    }

    private AceFlashPlan With(string key, string value)
    {
        List<Field> matches = _fields.FindAll(f => f.Key == key);
        if (matches.Count > 1) throw new FormatException($"The plan writes '{key}' twice.");
        if (matches.Count == 1)
        {
            return Parse($"{Text[..matches[0].Start]}{key}: {value}{Text[matches[0].End..]}");
        }
        int end = Text.IndexOf(Close, StringComparison.Ordinal);
        return Parse($"{Text[..end].TrimEnd()}\n{key}: {value}\n{Text[end..]}");
    }

    /// <summary>The last field of that name, as YAML loaders keep the last of a repeated key.</summary>
    private Field? Find(string key) => _fields.FindLast(f => f.Key == key);

    private string? Value(string key)
    {
        Field? field = Find(key);
        return field is null || field.IsNull || field.Value is "" or "N/A" ? null : field.Value;
    }

    /// <summary>True when an unquoted scalar reads as text rather than as a number, a truth value or null (YAML 1.1, what PyYAML resolves).</summary>
    private static bool IsTextScalar(string plain) => !NullScalar().IsMatch(plain) && !BooleanScalar().IsMatch(plain) && !NumberScalar().IsMatch(plain);

    /// <summary>One <c>key: value</c>, with the span it takes in the plan.</summary>
    private sealed record Field(string Key, string Value, bool IsText, bool IsNull, int Start, int End);

    /// <summary>Reads the flat mapping between two positions of the plan.</summary>
    private sealed class Reader(string text, int start, int end)
    {
        private int _at = start;

        public List<Field> ReadMapping()
        {
            List<Field> fields = [];
            // The mark and the first key share a line only when the model wrote no line break after it.
            while (_at < end && text[_at] is ' ' or '\n') _at++;
            while (_at < end)
            {
                if (text[_at] == '\n')
                {
                    _at++;
                    continue;
                }
                int blank = _at;
                while (blank < end && text[blank] == ' ') blank++;
                if (blank == end || text[blank] == '\n')
                {
                    _at = blank;
                    continue;
                }
                fields.Add(ReadField());
            }
            return fields;
        }

        private Field ReadField()
        {
            Match key = FieldKey().Match(text, _at, end - _at);
            if (!key.Success) throw Malformed("a line is not 'key: value'");
            int begin = _at;
            _at += key.Length;
            int colon = begin + key.Groups[1].Length + 1;
            while (_at < end && text[_at] == ' ') _at++;
            string name = key.Groups[1].Value;
            if (_at < end && text[_at] is '\'' or '"')
            {
                string quoted = ReadQuoted(text[_at]);
                int close = _at;
                while (_at < end && text[_at] == ' ') _at++;
                if (_at < end && text[_at] != '\n') throw Malformed("text follows a closing quote");
                return new Field(name, quoted, IsText: true, IsNull: false, begin, close);
            }
            (string value, int last) = ReadPlain();
            if (value.Length == 0) return new Field(name, "", IsText: false, IsNull: true, begin, colon);
            bool isNull = NullScalar().IsMatch(value);
            return new Field(name, value, IsTextScalar(value), isNull, begin, last);
        }

        /// <summary>A plain scalar: the rest of the line and the indented lines after it, folded.</summary>
        private (string Value, int End) ReadPlain()
        {
            StringBuilder value = new();
            int last = _at, breaks = 0;
            bool first = true;
            while (true)
            {
                int lineEnd = text.IndexOf('\n', _at, end - _at);
                if (lineEnd < 0) lineEnd = end;
                string line = text[_at..lineEnd].Trim(' ');
                if (line.Length > 0)
                {
                    if (first && line[0] is '[' or ']' or '{' or '}' or ',' or '#' or '&' or '*' or '!' or '|' or '>' or '%' or '@' or '`'
                        || first && line[0] is '-' or '?' or ':' && (line.Length == 1 || line[1] == ' '))
                    {
                        throw Malformed($"a value starts with '{line[0]}'");
                    }
                    if (line.Contains(": ", StringComparison.Ordinal) || line.EndsWith(':') || line.Contains(" #", StringComparison.Ordinal) || line.Contains('\t'))
                    {
                        throw Malformed("an unquoted value holds ': ', ' #' or a tab");
                    }
                    Fold(value, breaks);
                    value.Append(line);
                    last = _at + text[_at..lineEnd].TrimEnd(' ').Length;
                    breaks = 0;
                    first = false;
                }
                _at = lineEnd;
                if (_at >= end) break;
                // The scalar goes on while the next line with text on it is indented.
                int next = _at;
                while (next < end && text[next] is '\n' or ' ') next++;
                if (next >= end || text[next - 1] != ' ') break;
                _at++;
                breaks++;
            }
            return (value.ToString(), last);
        }

        private string ReadQuoted(char quote)
        {
            StringBuilder value = new();
            _at++;
            while (true)
            {
                if (_at >= end) throw Malformed("a quoted value is not closed");
                char c = text[_at];
                if (c == quote)
                {
                    _at++;
                    if (quote == '\'' && _at < end && text[_at] == '\'')
                    {
                        value.Append('\'');
                        _at++;
                        continue;
                    }
                    return value.ToString();
                }
                if (c == '\\' && quote == '"')
                {
                    ReadEscape(value);
                    continue;
                }
                if (c is ' ' or '\n')
                {
                    int from = _at, breaks = 0;
                    while (_at < end && text[_at] is ' ' or '\n')
                    {
                        if (text[_at] == '\n') breaks++;
                        _at++;
                    }
                    if (breaks == 0) value.Append(text, from, _at - from);
                    else Fold(value, breaks);
                    continue;
                }
                value.Append(c);
                _at++;
            }
        }

        private void ReadEscape(StringBuilder value)
        {
            if (_at + 1 >= end) throw Malformed("an escape is cut off");
            char c = text[_at + 1];
            _at += 2;
            int digits = c switch { 'x' => 2, 'u' => 4, 'U' => 8, _ => 0 };
            if (digits > 0)
            {
                if (_at + digits > end || !int.TryParse(text.AsSpan(_at, digits), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out int code) || code is < 0 or > 0x10FFFF)
                {
                    throw Malformed("a character code is not hexadecimal");
                }
                _at += digits;
                value.Append(code < 0x10000 ? ((char)code).ToString() : char.ConvertFromUtf32(code));
                return;
            }
            if (c == '\n')
            {
                // An escaped line break joins the lines; the indentation of the next one is not part of the value.
                while (_at < end && text[_at] is ' ' or '\n')
                {
                    if (text[_at] == '\n') value.Append('\n');
                    _at++;
                }
                return;
            }
            value.Append(c switch
            {
                '0' => '\0', 'a' => '\a', 'b' => '\b', 't' or '\t' => '\t', 'n' => '\n', 'v' => '\v', 'f' => '\f', 'r' => '\r', 'e' => '\u001b',
                ' ' => ' ', '"' => '"', '\\' => '\\', '/' => '/', 'N' => '\u0085', '_' => '\u00a0', 'L' => '\u2028', 'P' => '\u2029',
                _ => throw Malformed($"'\\{c}' is not an escape"),
            });
        }

        /// <summary>One line break folds to a space; each further one is kept.</summary>
        private static void Fold(StringBuilder value, int breaks)
        {
            if (breaks == 1) value.Append(' ');
            else if (breaks > 1) value.Append('\n', breaks - 1);
        }

        private static FormatException Malformed(string why) => new($"The plan is not a mapping the model writes: {why}.");
    }

    [GeneratedRegex(@"^([a-z_]+):([^\n]*)$", RegexOptions.Multiline | RegexOptions.CultureInvariant)]
    private static partial Regex FieldLine();

    [GeneratedRegex(@"\G([A-Za-z_][A-Za-z0-9_]*):(?= |\n|\z)", RegexOptions.CultureInvariant)]
    private static partial Regex FieldKey();

    [GeneratedRegex(@"\A(?:~|null|Null|NULL|)\z", RegexOptions.CultureInvariant)]
    private static partial Regex NullScalar();

    [GeneratedRegex(@"\A(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)\z", RegexOptions.CultureInvariant)]
    private static partial Regex BooleanScalar();

    [GeneratedRegex(@"\A(?:[-+]?(?:0|[1-9][0-9_]*)|[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?0x[0-9a-fA-F_]+|[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+(?:\.[0-9_]*)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))\z", RegexOptions.CultureInvariant)]
    private static partial Regex NumberScalar();
}
