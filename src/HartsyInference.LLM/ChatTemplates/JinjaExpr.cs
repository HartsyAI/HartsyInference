using System.Globalization;
using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Json;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>Expression AST + recursive-descent parser + value runtime for <see cref="JinjaEngine"/>.</summary>
internal abstract class Expr
{
    public abstract object? Eval(JinjaEngine.Scope scope);

    /// <summary>Direct sub-expressions, for static inspection of a compiled template (never used to render).</summary>
    public virtual IEnumerable<Expr> Children => [];
}

/// <summary>Dynamic-typed value helpers (string / bool / long / double / null / list / dict).</summary>
/// <summary>How <see cref="Values.ToJson(object?, JsonStyle)"/> writes JSON: the options of Python's <c>json.dumps</c> that chat templates pass to <c>tojson</c>.</summary>
internal sealed record JsonStyle(bool EnsureAscii, string ItemSeparator, string KeySeparator, bool SortKeys, int? Indent = null)
{
    /// <summary>What <c>tojson</c> does with no arguments in transformers: non-ASCII kept, Python's default separators, keys in insertion order.</summary>
    public static JsonStyle Default { get; } = new(false, ", ", ": ", false);
}

internal static class Values
{
    public static bool Truthy(object? v) => v switch
    {
        null => false,
        bool b => b,
        string s => s.Length > 0,
        long l => l != 0,
        double d => d != 0,
        System.Collections.ICollection c => c.Count > 0,
        _ => true,
    };

    public static string ToStr(object? v) => v switch
    {
        null => string.Empty,
        bool b => b ? "True" : "False",
        string s => s,
        long l => l.ToString(CultureInfo.InvariantCulture),
        double d => PyFloat(d),
        _ => v.ToString() ?? string.Empty,
    };

    // Jinja/Python iterates a string character-by-character (not an error) — e.g. Llama-3.2-Vision's chat
    // template does `for content in message['content']` unconditionally (before checking `content is string`)
    // to scan every message for image parts; a plain-string content must degrade to a char sequence, not throw.
    public static List<object?> AsList(object? v) => v switch
    {
        null => [],
        List<object?> l => l,
        string s => [.. s.Select(ch => (object?)ch.ToString())],
        // Iterating a mapping yields its keys (Jinja: for k in d, list(d), d|join, d|length); the pairs are not what a template asks for.
        Dictionary<string, object?> d => [.. d.Keys.Cast<object?>()],
        System.Collections.IEnumerable e => [.. e.Cast<object?>()],
        _ => throw new InvalidOperationException($"Value is not iterable: {v.GetType().Name}"),
    };

    /// <summary>Serializes a value to compact JSON for the <c>tojson</c> filter (used by tool-calling blocks in Qwen/Llama templates); handles the value graph the engine produces: null/bool/long/double/string/List/Dictionary.</summary>
    public static string ToJson(object? v) => ToJson(v, JsonStyle.Default);

    /// <summary>The <c>tojson</c> filter with Python's <c>json.dumps</c> options: <c>ensure_ascii</c>, <c>separators</c> and <c>sort_keys</c> (no <c>indent</c>).</summary>
    public static string ToJson(object? v, JsonStyle style)
    {
        StringBuilder sb = new();
        WriteJson(sb, v, style);
        return sb.ToString();
    }

    /// <summary>Parses JSON text into the value graph templates consume (the inverse of <see cref="ToJson"/>); throws <see cref="JsonException"/> on malformed text.</summary>
    public static object? ParseJson(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        return FromJson(doc.RootElement);
    }

    /// <summary>Converts a parsed JSON element into null/bool/long/double/string/List/Dictionary, keeping object key order.</summary>
    public static object? FromJson(JsonElement element)
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.Object:
                Dictionary<string, object?> dict = new();
                foreach (JsonProperty property in element.EnumerateObject()) dict[property.Name] = FromJson(property.Value);
                return dict;
            case JsonValueKind.Array:
                List<object?> list = new(element.GetArrayLength());
                foreach (JsonElement item in element.EnumerateArray()) list.Add(FromJson(item));
                return list;
            case JsonValueKind.String:
                return element.GetString();
            case JsonValueKind.True:
                return true;
            case JsonValueKind.False:
                return false;
            case JsonValueKind.Number:
                return element.TryGetInt64(out long whole) ? (object)whole : element.GetDouble();
            default:
                return null;
        }
    }

    /// <summary>Python's <c>repr(float)</c>: the shortest digits that round-trip, <c>1.0</c> for a whole number, an exponent only below 1e-4 or from 1e16 (<c>1e-05</c>, <c>1e+16</c>), <c>nan</c> and <c>inf</c>.</summary>
    internal static string PyFloat(double d)
    {
        if (double.IsNaN(d)) return "nan";
        if (double.IsInfinity(d)) return d > 0 ? "inf" : "-inf";
        return PythonJson.FloatRepr(d);
    }

    private static void WriteJson(StringBuilder sb, object? v, JsonStyle style, int level = 0)
    {
        switch (v)
        {
            case null: sb.Append("null"); break;
            case bool b: sb.Append(b ? "true" : "false"); break;
            case long l: sb.Append(l.ToString(CultureInfo.InvariantCulture)); break;
            case int i: sb.Append(i.ToString(CultureInfo.InvariantCulture)); break;
            case double d:
                sb.Append(double.IsNaN(d) ? "NaN" : double.IsInfinity(d) ? (d > 0 ? "Infinity" : "-Infinity") : PyFloat(d));
                break;
            case string s: WriteJsonString(sb, s, style.EnsureAscii); break;
            case Dictionary<string, object?> dict:
                if (dict.Count == 0) { sb.Append("{}"); break; }
                sb.Append('{');
                bool firstK = true;
                IEnumerable<KeyValuePair<string, object?>> entries = style.SortKeys ? dict.OrderBy(static kv => kv.Key, StringComparer.Ordinal) : dict;
                foreach (KeyValuePair<string, object?> kv in entries)
                {
                    if (!firstK) sb.Append(style.ItemSeparator);
                    firstK = false;
                    NewLine(sb, style, level + 1);
                    WriteJsonString(sb, kv.Key, style.EnsureAscii);
                    sb.Append(style.KeySeparator);
                    WriteJson(sb, kv.Value, style, level + 1);
                }
                NewLine(sb, style, level);
                sb.Append('}');
                break;
            default:
                List<object?> items = AsList(v);
                if (items.Count == 0) { sb.Append("[]"); break; }
                sb.Append('[');
                bool firstE = true;
                foreach (object? e in items)
                {
                    if (!firstE) sb.Append(style.ItemSeparator);
                    firstE = false;
                    NewLine(sb, style, level + 1);
                    WriteJson(sb, e, style, level + 1);
                }
                NewLine(sb, style, level);
                sb.Append(']');
                break;
        }
    }

    /// <summary>With an indent, a line break and the indent for <paramref name="level"/>; without one, nothing.</summary>
    private static void NewLine(StringBuilder sb, JsonStyle style, int level)
    {
        if (style.Indent is { } width) sb.Append('\n').Append(' ', width * level);
    }

    private static void WriteJsonString(StringBuilder sb, string s, bool ensureAscii) => PythonJson.WriteString(sb, s, ensureAscii);

    public static bool Eq(object? a, object? b)
    {
        if (a is null || b is null) return a is null && b is null;
        if (a is long la && b is long lb) return la == lb;
        if (a is bool ba && b is bool bb) return ba == bb;
        if (IsNum(a) && IsNum(b)) return ToD(a) == ToD(b);
        return string.Equals(ToStr(a), ToStr(b), StringComparison.Ordinal) && a is string == b is string
            || (a is string && b is string && (string)a == (string)b);
    }

    public static bool In(object? item, object? container) => container switch
    {
        string s => s.Contains(ToStr(item), StringComparison.Ordinal),
        Dictionary<string, object?> d => d.ContainsKey(ToStr(item)),
        System.Collections.IEnumerable e => e.Cast<object?>().Any(x => Eq(x, item)),
        _ => false,
    };

    public static bool IsNum(object? v) => v is long or double or int;
    public static double ToD(object? v) => v switch { long l => l, int i => i, double d => d, _ => 0 };
    /// <summary>Python <c>str.format</c> for the positional forms chat templates use: <c>{}</c> takes the next argument, <c>{n}</c> the nth, and doubled braces are literal.</summary>
    internal static string PyFormat(string format, IReadOnlyList<object?> values)
    {
        StringBuilder sb = new();
        int next = 0;
        for (int i = 0; i < format.Length; i++)
        {
            char c = format[i];
            if (c == '{' && i + 1 < format.Length && format[i + 1] == '{') { sb.Append('{'); i++; continue; }
            if (c == '}' && i + 1 < format.Length && format[i + 1] == '}') { sb.Append('}'); i++; continue; }
            if (c != '{') { sb.Append(c); continue; }
            int close = format.IndexOf('}', i);
            if (close < 0) throw new FormatException("Single '{' encountered in format string.");
            string field = format[(i + 1)..close];
            int index = field.Length == 0 ? next++ : int.TryParse(field, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int n) ? n : throw new FormatException($"Unsupported format field '{field}'.");
            if (index >= values.Count) throw new FormatException($"Format index {index} is out of range.");
            sb.Append(Values.ToStr(values[index]));
            i = close;
        }
        return sb.ToString();
    }
}

// ── Literal / variable / unary / binary / ternary ──────────────────────────────────────────────────────
internal sealed class LiteralExpr(object? value) : Expr
{
    public object? Value => value;

    public override object? Eval(JinjaEngine.Scope scope) => value;
}

internal sealed class VarExpr(string name) : Expr
{
    public override object? Eval(JinjaEngine.Scope scope) => scope.Get(name);
    public string GetName() => name;
}

internal sealed class MemberExpr(Expr target, string name) : Expr
{
    public override IEnumerable<Expr> Children => [target];

    public override object? Eval(JinjaEngine.Scope scope)
    {
        object? t = target.Eval(scope);
        return t is Dictionary<string, object?> d && d.TryGetValue(name, out object? v) ? v : null;
    }
    public string Name => name;
    public Expr Target => target;
}

internal sealed class IndexExpr(Expr target, Expr index) : Expr
{
    public Expr Index => index;
    public override IEnumerable<Expr> Children => [target, index];

    public override object? Eval(JinjaEngine.Scope scope)
    {
        object? t = target.Eval(scope);
        object? k = index.Eval(scope);
        if (t is Dictionary<string, object?> d) return d.TryGetValue(Values.ToStr(k), out object? v) ? v : null;
        // Python semantics: a negative index counts from the end, so split('</think>')[-1] is the last piece.
        if (t is List<object?> l && k is long i)
        {
            long at = i < 0 ? i + l.Count : i;
            if (at >= 0 && at < l.Count) return l[(int)at];
        }
        return null;
    }
}

internal sealed class UnaryNotExpr(Expr inner) : Expr
{
    public override IEnumerable<Expr> Children => [inner];

    public override object? Eval(JinjaEngine.Scope scope) => !Values.Truthy(inner.Eval(scope));
}

/// <summary>Python-style <c>target[start:stop:step]</c>; <paramref name="step"/> is null for the common two-part form, but negative steps (Qwen3.5's <c>messages[::-1]</c> history reversal) are handled explicitly rather than falling back to a step-1 slice.</summary>
internal sealed class SliceExpr(Expr target, Expr? start, Expr? stop, Expr? step) : Expr
{
    public override IEnumerable<Expr> Children => new[] { target, start, stop, step }.OfType<Expr>();

    public override object? Eval(JinjaEngine.Scope scope)
    {
        object? t = target.Eval(scope);
        List<object?> list = Values.AsList(t);
        int n = list.Count;
        int st = step is null ? 1 : (int)Values.ToD(step.Eval(scope));
        if (st == 0) throw new FormatException("Jinja slice step cannot be 0.");

        List<object?> slice = [];
        if (st > 0)
        {
            int lo = Norm(start?.Eval(scope), 0, n);
            int hi = Norm(stop?.Eval(scope), n, n);
            if (lo < 0) lo = 0; if (hi > n) hi = n;
            for (int i = lo; i < hi; i += st) slice.Add(list[i]);
        }
        else
        {
            // Negative step: Python's implicit bounds flip (default start = last index, default stop =
            // "before index 0", i.e. unbounded downward) rather than reusing the positive-step defaults.
            int lo = Norm(start?.Eval(scope), n - 1, n);
            int hi = Norm(stop?.Eval(scope), -1, n);
            if (lo > n - 1) lo = n - 1; if (hi < -1) hi = -1;
            for (int i = lo; i > hi; i += st) if (i >= 0 && i < n) slice.Add(list[i]);
        }
        return t is string ? string.Concat(slice.Select(Values.ToStr)) : slice;
    }
    private static int Norm(object? v, int def, int n)
    {
        if (v is null) return def;
        int i = (int)Values.ToD(v);
        return i < 0 ? n + i : i;
    }
}

internal sealed class BinaryExpr(string op, Expr left, Expr right) : Expr
{
    public string Op => op;
    public Expr Left => left;
    public Expr Right => right;
    public override IEnumerable<Expr> Children => [left, right];

    public override object? Eval(JinjaEngine.Scope scope)
    {
        if (op == "and") return Values.Truthy(left.Eval(scope)) ? right.Eval(scope) : left.Eval(scope);
        if (op == "or") { object? l = left.Eval(scope); return Values.Truthy(l) ? l : right.Eval(scope); }

        object? a = left.Eval(scope);
        object? b = right.Eval(scope);
        return op switch
        {
            "==" => Values.Eq(a, b),
            "!=" => !Values.Eq(a, b),
            "in" => Values.In(a, b),
            "notin" => !Values.In(a, b),
            "<" => Values.ToD(a) < Values.ToD(b),
            ">" => Values.ToD(a) > Values.ToD(b),
            "<=" => Values.ToD(a) <= Values.ToD(b),
            ">=" => Values.ToD(a) >= Values.ToD(b),
            "~" => Values.ToStr(a) + Values.ToStr(b),
            "+" => a is List<object?> la && b is List<object?> lb ? (object)new List<object?>([.. la, .. lb])
                : Values.IsNum(a) && Values.IsNum(b) ? (object)((long)Values.ToD(a) + (long)Values.ToD(b)) : Values.ToStr(a) + Values.ToStr(b),
            "-" => (object)((long)Values.ToD(a) - (long)Values.ToD(b)),
            "*" => (object)((long)Values.ToD(a) * (long)Values.ToD(b)),
            "//" => (object)((long)Values.ToD(a) / (long)Values.ToD(b)),
            "/" => (object)(Values.ToD(a) / Values.ToD(b)),
            "%" => (object)((long)Values.ToD(a) % (long)Values.ToD(b)),
            _ => throw new NotSupportedException($"Jinja operator '{op}'"),
        };
    }
}

/// <summary>Unary <c>-x</c>, retaining the operand's numeric type.</summary>
internal sealed class UnaryMinusExpr(Expr operand) : Expr
{
    public override IEnumerable<Expr> Children => [operand];

    public override object? Eval(JinjaEngine.Scope scope)
    {
        object? value = operand.Eval(scope);
        return value is double d ? (object)-d : -(long)Values.ToD(value);
    }
}

internal sealed class TernaryExpr(Expr cond, Expr ifTrue, Expr ifFalse) : Expr
{
    public override IEnumerable<Expr> Children => [cond, ifTrue, ifFalse];

    public override object? Eval(JinjaEngine.Scope scope) => Values.Truthy(cond.Eval(scope)) ? ifTrue.Eval(scope) : ifFalse.Eval(scope);
}

internal sealed class FilterExpr(Expr inner, string name, List<Expr> args) : Expr
{
    public override IEnumerable<Expr> Children => [inner, .. args];

    public override object? Eval(JinjaEngine.Scope scope)
    {
        object? v = inner.Eval(scope);
        switch (name)
        {
            case "trim": return Values.ToStr(v).Trim();
            // Identity: this engine never HTML-escapes, so "safe" has nothing to undo (templates use it around tojson output).
            case "safe": return v;
            case "lower": return Values.ToStr(v).ToLowerInvariant();
            case "upper": return Values.ToStr(v).ToUpperInvariant();
            case "capitalize":
            {
                // Python str.capitalize: first character upper, the rest lower.
                string cap = Values.ToStr(v);
                return cap.Length == 0 ? cap : char.ToUpperInvariant(cap[0]) + cap[1..].ToLowerInvariant();
            }
            // length/count: char count for strings, element count for sequences/dicts (Jinja semantics).
            case "length": case "count":
                return v is string sLen ? (long)sLen.Length : (long)Values.AsList(v).Count;
            case "first":
                if (v is string sFirst) return sFirst.Length > 0 ? sFirst[0].ToString() : "";
                { List<object?> lf = Values.AsList(v); return lf.Count > 0 ? lf[0] : null; }
            case "last":
                if (v is string sLast) return sLast.Length > 0 ? sLast[^1].ToString() : "";
                { List<object?> ll = Values.AsList(v); return ll.Count > 0 ? ll[^1] : null; }
            case "join":
                { string sep = args.Count > 0 ? Values.ToStr(args[0].Eval(scope)) : "";
                  return string.Join(sep, Values.AsList(v).Select(Values.ToStr)); }
            // Filter form of dict.items(): the template's tool_call.arguments|items.
            case "items":
                if (v is Dictionary<string, object?> dict) return dict.Select(kv => (object?)new List<object?> { kv.Key, kv.Value }).ToList();
                throw new InvalidOperationException("Jinja filter 'items' needs a mapping.");
            case "float": return Float(v, scope);
            case "dictsort": return DictSort(v, scope);
            case "tojson": return Values.ToJson(v, ReadJsonStyle(scope));
            case "selectattr": return SelectAttribute(v, scope, keep: true);
            case "rejectattr": return SelectAttribute(v, scope, keep: false);
            case "map": return Map(v, scope);
            case "unique": return Unique(v, scope);
            case "list": return Values.AsList(v);
            case "string": return Values.ToStr(v);
            case "replace": return Replace(Values.ToStr(v), args, scope);
            case "default":
                { // Jinja2: only an undefined value takes the default, unless the second argument asks for any falsy one.
                  bool onFalsy = args.Count > 1 && Values.Truthy(args[1].Eval(scope));
                  return (onFalsy ? !Values.Truthy(v) : v is null) && args.Count > 0 ? args[0].Eval(scope) : v; }
            default: throw new NotSupportedException($"Jinja filter '{name}'");
        }
    }

    /// <summary>Jinja's float conversion with a caller-supplied fallback for unconvertible values.</summary>
    private object? Float(object? value, JinjaEngine.Scope scope)
    {
        if (Values.IsNum(value)) return Values.ToD(value);
        if (value is bool flag) return flag ? 1.0 : 0.0;
        if (value is string s && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double number)) return number;
        return args.Count == 0 ? 0.0 : args[0].Eval(scope);
    }

    /// <summary>Jinja dictsort returns key/value pairs in stable order. Inkling sorts tool argument keys case-sensitively.</summary>
    private List<object?> DictSort(object? value, JinjaEngine.Scope scope)
    {
        if (value is not Dictionary<string, object?> map) throw new InvalidOperationException("Jinja filter 'dictsort' needs a mapping.");
        (List<object?> positional, Dictionary<string, object?> named) = Evaluate(scope);
        object? Option(int index, string key) => positional.Count > index ? positional[index] : named.GetValueOrDefault(key);
        bool caseSensitive = Values.Truthy(Option(0, "case_sensitive"));
        object? by = Option(1, "by");
        if (by is not (null or "key" or "value")) throw new FormatException("Jinja 'dictsort' sorts by key or value.");
        bool reverse = Values.Truthy(Option(2, "reverse"));
        object? SortKey(KeyValuePair<string, object?> entry)
        {
            object? key = by is "value" ? entry.Value : entry.Key;
            return !caseSensitive && key is string text ? text.ToLowerInvariant() : key;
        }
        Comparer<object?> comparer = Comparer<object?>.Create(static (a, b) =>
            a is string x && b is string y ? string.CompareOrdinal(x, y)
            : Values.IsNum(a) && Values.IsNum(b) ? Values.ToD(a).CompareTo(Values.ToD(b))
            : throw new InvalidOperationException("Jinja 'dictsort' needs comparable values."));
        return (reverse ? map.OrderByDescending(SortKey, comparer) : map.OrderBy(SortKey, comparer))
            .Select(static kv => (object?)new List<object?> { kv.Key, kv.Value }).ToList();
    }

    /// <summary>The arguments of the filter call split into positional values and <c>name=value</c> ones.</summary>
    private (List<object?> Positional, Dictionary<string, object?> Named) Evaluate(JinjaEngine.Scope scope)
    {
        List<object?> positional = [];
        Dictionary<string, object?> named = new(StringComparer.Ordinal);
        foreach (Expr a in args)
        {
            if (a is NamedArgExpr na) named[na.Name] = na.Value.Eval(scope);
            else positional.Add(a.Eval(scope));
        }
        return (positional, named);
    }

    /// <summary>The options of transformers' <c>tojson</c> override (<c>ensure_ascii</c>, <c>indent</c>, <c>separators</c>, <c>sort_keys</c>, in that positional order).</summary>
    private JsonStyle ReadJsonStyle(JinjaEngine.Scope scope)
    {
        (List<object?> positional, Dictionary<string, object?> named) = Evaluate(scope);
        string[] order = ["ensure_ascii", "indent", "separators", "sort_keys"];
        for (int i = 0; i < positional.Count; i++)
        {
            if (i >= order.Length) throw new FormatException("Jinja 'tojson' takes at most four arguments.");
            named[order[i]] = positional[i];
        }
        JsonStyle style = JsonStyle.Default;
        foreach (KeyValuePair<string, object?> option in named)
        {
            switch (option.Key)
            {
                case "ensure_ascii": style = style with { EnsureAscii = Values.Truthy(option.Value) }; break;
                case "sort_keys": style = style with { SortKeys = Values.Truthy(option.Value) }; break;
                case "indent":
                    if (option.Value is null) break;
                    if (!Values.IsNum(option.Value) || Values.ToD(option.Value) < 0) throw new FormatException("Jinja 'tojson' indent must be a non-negative number.");
                    style = style with { Indent = (int)Values.ToD(option.Value) };
                    break;
                case "separators":
                    if (option.Value is null) break;
                    if (option.Value is not List<object?> { Count: 2 } pair) throw new FormatException("Jinja 'tojson' separators must be a pair of strings.");
                    style = style with { ItemSeparator = Values.ToStr(pair[0]), KeySeparator = Values.ToStr(pair[1]) };
                    break;
                default: throw new NotSupportedException($"Jinja 'tojson' argument '{option.Key}'");
            }
        }
        // json.dumps with an indent and no separators drops the space after the item comma.
        if (style.Indent is not null && !named.ContainsKey("separators")) style = style with { ItemSeparator = "," };
        return style;
    }

    /// <summary>Jinja's attribute lookup for <c>selectattr</c>, <c>rejectattr</c>, <c>map</c> and <c>unique</c>: a dotted path through mappings and list indexes; not found is Jinja's undefined.</summary>
    private static (bool Found, object? Value) Attribute(object? item, string path)
    {
        object? current = item;
        foreach (string segment in path.Split('.'))
        {
            if (current is Dictionary<string, object?> map && map.TryGetValue(segment, out object? next)) current = next;
            else if (current is List<object?> list && int.TryParse(segment, System.Globalization.NumberStyles.None, CultureInfo.InvariantCulture, out int index) && index < list.Count) current = list[index];
            else return (false, null);
        }
        return (true, current);
    }

    /// <summary><c>selectattr(attribute[, test[, argument]])</c> and <c>rejectattr</c>: the items whose attribute passes the test (truthy when none is named).</summary>
    private object? SelectAttribute(object? v, JinjaEngine.Scope scope, bool keep)
    {
        (List<object?> positional, _) = Evaluate(scope);
        if (positional.Count == 0) throw new FormatException($"Jinja '{(keep ? "selectattr" : "rejectattr")}' needs an attribute name.");
        string attribute = Values.ToStr(positional[0]);
        string? test = positional.Count > 1 ? Values.ToStr(positional[1]) : null;
        object? argument = positional.Count > 2 ? positional[2] : null;
        List<object?> result = [];
        foreach (object? item in Values.AsList(v))
        {
            (bool found, object? value) = Attribute(item, attribute);
            bool passes = test is null ? found && Values.Truthy(value) : RunTest(test, found, value, argument);
            if (passes == keep) result.Add(item);
        }
        return result;
    }

    private static bool RunTest(string test, bool found, object? value, object? argument) => test switch
    {
        "defined" => found,
        "undefined" => !found,
        "none" => found && value is null,
        "string" => found && value is string,
        "mapping" => found && value is Dictionary<string, object?>,
        "number" => found && Values.IsNum(value),
        "boolean" => found && value is bool,
        "sequence" => found && value is List<object?> or string,
        "iterable" => found && value is System.Collections.IEnumerable,
        "true" => found && value is true,
        "false" => found && value is false,
        "eq" or "equalto" or "==" => found && Values.Eq(value, argument),
        "ne" or "!=" => !found || !Values.Eq(value, argument),
        "in" => found && Values.In(value, argument),
        "lt" or "lessthan" or "<" => found && Compare(value, argument) < 0,
        "le" or "<=" => found && Compare(value, argument) <= 0,
        "gt" or "greaterthan" or ">" => found && Compare(value, argument) > 0,
        "ge" or ">=" => found && Compare(value, argument) >= 0,
        _ => throw new NotSupportedException($"Jinja test '{test}' in selectattr/rejectattr"),
    };

    private static int Compare(object? a, object? b) => Values.IsNum(a) && Values.IsNum(b) ? Values.ToD(a).CompareTo(Values.ToD(b)) : string.CompareOrdinal(Values.ToStr(a), Values.ToStr(b));

    /// <summary><c>map(attribute='name'[, default=...])</c>, or <c>map('filter', args...)</c>: each item's attribute, or each item through the named filter.</summary>
    private object? Map(object? v, JinjaEngine.Scope scope)
    {
        (List<object?> positional, Dictionary<string, object?> named) = Evaluate(scope);
        List<object?> items = Values.AsList(v);
        if (named.TryGetValue("attribute", out object? attribute))
        {
            bool hasDefault = named.TryGetValue("default", out object? fallback);
            string path = Values.ToStr(attribute);
            return items.Select(item => Attribute(item, path) is (true, var found) ? found : hasDefault ? fallback : null).ToList();
        }
        if (positional.Count == 0) throw new FormatException("Jinja 'map' needs an attribute= or a filter name.");
        string filter = Values.ToStr(positional[0]);
        List<Expr> rest = [.. positional.Skip(1).Select(static p => (Expr)new LiteralExpr(p))];
        return items.Select(item => new FilterExpr(new LiteralExpr(item), filter, rest).Eval(scope)).ToList();
    }

    /// <summary><c>unique([case_sensitive=False][, attribute=...])</c>: the first of each distinct value, in order; strings compare without regard to case unless asked.</summary>
    private object? Unique(object? v, JinjaEngine.Scope scope)
    {
        (_, Dictionary<string, object?> named) = Evaluate(scope);
        bool caseSensitive = named.TryGetValue("case_sensitive", out object? cs) && Values.Truthy(cs);
        string? attribute = named.TryGetValue("attribute", out object? attr) && attr is not null ? Values.ToStr(attr) : null;
        List<object?> seen = [], result = [];
        foreach (object? item in Values.AsList(v))
        {
            object? key = attribute is null ? item : Attribute(item, attribute).Value;
            if (!caseSensitive && key is string text) key = text.ToLowerInvariant();
            if (seen.Any(existing => Values.Eq(existing, key))) continue;
            seen.Add(key);
            result.Add(item);
        }
        return result;
    }

    /// <summary>Jinja's <c>replace(old, new[, count])</c>: every occurrence, or only the first <c>count</c> when given (Python <c>str.replace</c>).</summary>
    private static string Replace(string s, List<Expr> args, JinjaEngine.Scope scope)
    {
        if (args.Count < 2) throw new FormatException("Jinja 'replace' filter needs the old and new strings.");
        string from = Values.ToStr(args[0].Eval(scope)), to = Values.ToStr(args[1].Eval(scope));
        long count = args.Count > 2 ? (long)Values.ToD(args[2].Eval(scope)) : -1;
        if (count < 0) return from.Length == 0 ? s : s.Replace(from, to, StringComparison.Ordinal);
        System.Text.StringBuilder sb = new(s.Length);
        int at = 0;
        for (long done = 0; done < count && from.Length > 0; done++)
        {
            int hit = s.IndexOf(from, at, StringComparison.Ordinal);
            if (hit < 0) break;
            sb.Append(s, at, hit - at).Append(to);
            at = hit + from.Length;
        }
        return sb.Append(s, at, s.Length - at).ToString();
    }
}

/// <summary>A <c>**mapping</c> argument in a call: the mapping's keys are keyword arguments. It evaluates to the mapping.</summary>
internal sealed class SpreadArgExpr(Expr value) : Expr
{
    public override IEnumerable<Expr> Children => [value];

    public Expr Value => value;

    public override object? Eval(JinjaEngine.Scope scope) => value.Eval(scope);
}

/// <summary>A keyword argument <c>name=value</c> in a call; evaluates to its value so positional consumers work, while <see cref="CallExpr"/> for <c>namespace(...)</c> inspects the name.</summary>
internal sealed class NamedArgExpr(string name, Expr value) : Expr
{
    public override IEnumerable<Expr> Children => [value];

    public string Name => name;
    public Expr Value => value;
    public override object? Eval(JinjaEngine.Scope scope) => value.Eval(scope);
}

internal sealed class CallExpr(Expr callee, List<Expr> args) : Expr
{
    /// <summary>The mapping a dict method was called on; anything else is a template error.</summary>
    private static Dictionary<string, object?> Mapping(object? target, string method) => target as Dictionary<string, object?>
        ?? throw new InvalidOperationException($"Jinja '.{method}()' needs a mapping, got {target?.GetType().Name ?? "none"}.");

    public Expr Callee => callee;
    public List<Expr> Args => args;
    public override IEnumerable<Expr> Children => [callee, .. args];

    public override object? Eval(JinjaEngine.Scope scope)
    {
        // Method calls on the result of a member access (e.g. content.strip()).
        if (callee is MemberExpr m)
        {
            object? target = m.Target.Eval(scope);
            string s = Values.ToStr(target);
            object? Arg(int idx) => idx < args.Count ? args[idx].Eval(scope) : null;
            return m.Name switch
            {
                // With an argument these strip exactly those characters (Python semantics), not all whitespace.
                "strip" => Arg(0) is { } sc ? s.Trim(Values.ToStr(sc).ToCharArray()) : s.Trim(),
                "lstrip" => Arg(0) is { } lc ? s.TrimStart(Values.ToStr(lc).ToCharArray()) : s.TrimStart(),
                "rstrip" => Arg(0) is { } rc ? s.TrimEnd(Values.ToStr(rc).ToCharArray()) : s.TrimEnd(),
                "lower" => s.ToLowerInvariant(),
                "upper" => s.ToUpperInvariant(),
                "title" => CultureInfo.InvariantCulture.TextInfo.ToTitleCase(s),
                "capitalize" => s.Length == 0 ? s : char.ToUpperInvariant(s[0]) + s[1..].ToLowerInvariant(),
                "startswith" => s.StartsWith(Values.ToStr(Arg(0)), StringComparison.Ordinal),
                "endswith" => s.EndsWith(Values.ToStr(Arg(0)), StringComparison.Ordinal),
                "replace" => s.Replace(Values.ToStr(Arg(0)), Values.ToStr(Arg(1))),
                "split" => SplitString(s, Arg(0)),
                "format" => Values.PyFormat(s, [.. args.Select(a => a.Eval(scope))]),
                "get" => target is Dictionary<string, object?> d ? (d.TryGetValue(Values.ToStr(Arg(0)), out object? gv) ? gv : Arg(1)) : Arg(1),
                "items" => Mapping(target, m.Name).Select(kv => (object?)new List<object?> { kv.Key, kv.Value }).ToList(),
                "keys" => Mapping(target, m.Name).Keys.Cast<object?>().ToList(),
                "values" => Mapping(target, m.Name).Values.ToList(),
                _ => throw new NotSupportedException($"Jinja method '{m.Name}'"),
            };
        }
        // Bare function calls templates use: raise_exception, namespace, strftime_now.
        if (callee is VarExpr v)
        {
            if (scope.Get(v.GetName()) is JinjaEngine.MacroDef macro)
            {
                List<object?> positional = [];
                Dictionary<string, object?> named = [];
                foreach (Expr a in args)
                {
                    if (a is NamedArgExpr na) named[na.Name] = na.Value.Eval(scope);
                    else if (a is SpreadArgExpr spread) Spread(spread, scope, named);
                    else positional.Add(a.Eval(scope));
                }
                return macro.Invoke(positional, named, scope);
            }
            switch (v.GetName())
            {
                case "raise_exception" or "raise":
                    throw new ChatTemplateRaiseException("chat template raised: " + (args.Count > 0 ? Values.ToStr(args[0].Eval(scope)) : ""));
                case "namespace":
                {
                    Dictionary<string, object?> ns = new();
                    foreach (Expr a in args)
                    {
                        if (a is NamedArgExpr na) ns[na.Name] = na.Value.Eval(scope);
                        else if (a is SpreadArgExpr spread) Spread(spread, scope, ns);
                    }
                    return ns;
                }
                case "dict":
                {
                    // Python's dict(mapping_or_pairs, **overrides): a new mapping, the positional argument's entries first, then the keywords.
                    Dictionary<string, object?> made = new(StringComparer.Ordinal);
                    foreach (Expr a in args)
                    {
                        if (a is NamedArgExpr na) made[na.Name] = na.Value.Eval(scope);
                        else if (a is SpreadArgExpr spread) Spread(spread, scope, made);
                        else CopyInto(a.Eval(scope), made);
                    }
                    return made;
                }
                case "strftime_now":
                    // Date-string helper used in some default system prompts; value is not load-bearing.
                    return "01 Jan 2025";
                case "range":
                {
                    // Python/Jinja range(stop) / range(start, stop) / range(start, stop, step) — Gemma-4's chat
                    // template walks message history backwards via range(idx-1, -1, -1).
                    long start = 0, step = 1;
                    long stop = (long)Values.ToD(args[0].Eval(scope));
                    if (args.Count >= 2) { start = stop; stop = (long)Values.ToD(args[1].Eval(scope)); }
                    if (args.Count >= 3) step = (long)Values.ToD(args[2].Eval(scope));
                    List<object?> result = [];
                    if (step > 0) for (long x = start; x < stop; x += step) result.Add(x);
                    else if (step < 0) for (long x = start; x > stop; x += step) result.Add(x);
                    return result;
                }
            }
        }
        throw new NotSupportedException("Unsupported Jinja call expression.");
    }

    private static void Spread(SpreadArgExpr spread, JinjaEngine.Scope scope, Dictionary<string, object?> into)
    {
        if (spread.Value.Eval(scope) is not Dictionary<string, object?> map) throw new InvalidOperationException("Jinja '**' needs a mapping.");
        foreach (KeyValuePair<string, object?> kv in map) into[kv.Key] = kv.Value;
    }

    /// <summary>The positional argument of <c>dict(...)</c>: a mapping, or a list of key/value pairs.</summary>
    private static void CopyInto(object? source, Dictionary<string, object?> into)
    {
        switch (source)
        {
            case null: break;
            case Dictionary<string, object?> map:
                foreach (KeyValuePair<string, object?> kv in map) into[kv.Key] = kv.Value;
                break;
            case List<object?> pairs:
                foreach (object? pair in pairs)
                {
                    if (pair is not List<object?> { Count: 2 } kv) throw new InvalidOperationException("Jinja 'dict' needs a mapping or a list of key/value pairs.");
                    into[Values.ToStr(kv[0])] = kv[1];
                }
                break;
            default: throw new InvalidOperationException("Jinja 'dict' needs a mapping or a list of key/value pairs.");
        }
    }

    private static List<object?> SplitString(string s, object? sep)
    {
        string[] parts = sep is null ? s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
            : s.Split(Values.ToStr(sep));
        List<object?> list = new(parts.Length);
        foreach (string p in parts) list.Add(p);
        return list;
    }
}

internal static class ExprParser
{
    public static Expr ParseExpr(string src)
    {
        Tokenizer tz = new(src);
        Expr e = ParseTernary(tz);
        tz.ExpectEnd();
        return e;
    }

    /// <summary>Parses a <c>{% for x in SEQ [if FILTER] %}</c> tag's iterable at the <c>or_expr</c> level, deliberately NOT <see cref="ParseTernary"/> — real Jinja disallows a bare ternary here since <c>a if c else b</c> and <c>seq if filter</c> would otherwise be ambiguous.</summary>
    public static (Expr seq, Expr? filter) ParseForIterable(string src)
    {
        Tokenizer tz = new(src);
        Expr seq = ParseOr(tz);
        Expr? filter = tz.TryKeyword("if") ? ParseOr(tz) : null;
        tz.ExpectEnd();
        return (seq, filter);
    }

    private static Expr ParseTernary(Tokenizer t)
    {
        Expr e = ParseOr(t);
        if (t.TryKeyword("if"))
        {
            Expr cond = ParseOr(t);
            t.ExpectKeyword("else");
            Expr other = ParseTernary(t);
            return new TernaryExpr(cond, e, other);
        }
        return e;
    }

    private static Expr ParseOr(Tokenizer t)
    {
        Expr e = ParseAnd(t);
        while (t.TryKeyword("or")) e = new BinaryExpr("or", e, ParseAnd(t));
        return e;
    }

    private static Expr ParseAnd(Tokenizer t)
    {
        Expr e = ParseNot(t);
        while (t.TryKeyword("and")) e = new BinaryExpr("and", e, ParseNot(t));
        return e;
    }

    private static Expr ParseNot(Tokenizer t)
    {
        if (t.TryKeyword("not")) return new UnaryNotExpr(ParseNot(t));
        return ParseComparison(t);
    }

    private static Expr ParseComparison(Tokenizer t)
    {
        Expr e = ParseConcat(t);
        while (true)
        {
            if (t.TryKeyword("is"))
            {
                bool neg = t.TryKeyword("not");
                string test = t.ReadIdent();
                // A comparison test reads one argument as Jinja does (a primary with postfix, so `eq(x)` works too) and is the operator.
                if (IsTestExpr.ComparisonOperator(test) is { } op)
                {
                    Expr comparison = new BinaryExpr(op, e, ParsePostfix(t));
                    e = neg ? new UnaryNotExpr(comparison) : comparison;
                    continue;
                }
                e = new IsTestExpr(e, test, neg, IsTestExpr.TakesArgument(test) ? ParsePostfix(t) : null);
                continue;
            }
            if (t.TrySymbol("==")) e = new BinaryExpr("==", e, ParseConcat(t));
            else if (t.TrySymbol("!=")) e = new BinaryExpr("!=", e, ParseConcat(t));
            else if (t.TrySymbol("<=")) e = new BinaryExpr("<=", e, ParseConcat(t));
            else if (t.TrySymbol(">=")) e = new BinaryExpr(">=", e, ParseConcat(t));
            else if (t.TrySymbol("<")) e = new BinaryExpr("<", e, ParseConcat(t));
            else if (t.TrySymbol(">")) e = new BinaryExpr(">", e, ParseConcat(t));
            else if (t.TryKeyword("not")) { t.ExpectKeyword("in"); e = new BinaryExpr("notin", e, ParseConcat(t)); }
            else if (t.TryKeyword("in")) e = new BinaryExpr("in", e, ParseConcat(t));
            else break;
        }
        return e;
    }

    private static Expr ParseConcat(Tokenizer t)
    {
        Expr e = ParseMulDiv(t);
        while (true)
        {
            if (t.TrySymbol("~")) e = new BinaryExpr("~", e, ParseMulDiv(t));
            else if (t.TrySymbol("+")) e = new BinaryExpr("+", e, ParseMulDiv(t));
            else if (t.TrySymbol("-")) e = new BinaryExpr("-", e, ParseMulDiv(t));
            else break;
        }
        return e;
    }

    /// <summary>Multiplicative level (binds tighter than +/-): <c>*</c>, <c>//</c> (int div), <c>/</c>, <c>%</c> (modulo — used by chat templates like Gemma's <c>loop.index0 % 2</c>); <c>//</c> is tried before <c>/</c>.</summary>
    private static Expr ParseMulDiv(Tokenizer t)
    {
        Expr e = ParseUnary(t);
        while (true)
        {
            if (t.TrySymbol("*")) e = new BinaryExpr("*", e, ParseUnary(t));
            else if (t.TrySymbol("//")) e = new BinaryExpr("//", e, ParseUnary(t));
            else if (t.TrySymbol("/")) e = new BinaryExpr("/", e, ParseUnary(t));
            else if (t.TrySymbol("%")) e = new BinaryExpr("%", e, ParseUnary(t));
            else break;
        }
        return e;
    }

    /// <summary>Unary <c>-</c>/<c>+</c> (e.g. the literal <c>-1</c> arg to <c>range(x, -1, -1)</c> in Gemma-4's tool-calling template); binds tighter than <c>*</c>/<c>/</c> matching Python/Jinja precedence, right-recursive so <c>--x</c> parses.</summary>
    private static Expr ParseUnary(Tokenizer t)
    {
        if (t.TrySymbol("-")) return new UnaryMinusExpr(ParseUnary(t));
        if (t.TrySymbol("+")) return ParseUnary(t);
        return ParsePostfix(t);
    }

    private static Expr ParsePostfix(Tokenizer t)
    {
        Expr e = ParsePrimary(t);
        while (true)
        {
            if (t.TrySymbol("."))
            {
                // Jinja also reads `list.0` as the item at that index.
                if (t.TryNumber(out object? item, integerOnly: true)) e = new IndexExpr(e, new LiteralExpr(item));
                else e = new MemberExpr(e, t.ReadIdent());
            }
            else if (t.TrySymbol("["))
            {
                Expr? start = null;
                if (!t.TrySymbol(":"))
                {
                    start = ParseTernary(t);
                    if (t.TrySymbol("]")) { e = new IndexExpr(e, start); continue; }
                    t.ExpectSymbol(":");
                }
                Expr? stop = null;
                Expr? step = null;
                if (!t.TrySymbol("]"))
                {
                    if (!t.TrySymbol(":"))
                    {
                        stop = ParseTernary(t);
                        if (t.TrySymbol("]")) { e = new SliceExpr(e, start, stop, null); continue; }
                        t.ExpectSymbol(":");
                    }
                    if (!t.TrySymbol("]"))
                    {
                        step = ParseTernary(t);
                        t.ExpectSymbol("]");
                    }
                }
                e = new SliceExpr(e, start, stop, step);
            }
            else if (t.TrySymbol("("))
            {
                List<Expr> args = ParseArgs(t);
                e = new CallExpr(e, args);
            }
            else if (t.TrySymbol("|"))
            {
                string fname = t.ReadIdent();
                List<Expr> args = t.TrySymbol("(") ? ParseArgs(t) : [];
                e = new FilterExpr(e, fname, args);
            }
            else break;
        }
        return e;
    }

    private static List<Expr> ParseArgs(Tokenizer t)
    {
        List<Expr> args = [];
        if (t.TrySymbol(")")) return args;
        do
        {
            // Mapping spread: **expr contributes every key of the mapping as a keyword argument.
            if (t.TrySymbol("**")) { args.Add(new SpreadArgExpr(ParseTernary(t))); continue; }
            // Keyword argument: ident '=' expr (but not '==', which is a comparison).
            int save = t.Save();
            if (t.TryReadIdent(out string name) && !t.PeekSymbol("==") && t.TrySymbol("="))
                args.Add(new NamedArgExpr(name, ParseTernary(t)));
            else { t.Restore(save); args.Add(ParseTernary(t)); }
        } while (t.TrySymbol(","));
        t.ExpectSymbol(")");
        return args;
    }

    private static Expr ParsePrimary(Tokenizer t)
    {
        if (t.TryString(out string str)) return new LiteralExpr(str);
        if (t.TryNumber(out object? num)) return new LiteralExpr(num);
        if (t.TrySymbol("("))
        {
            if (t.TrySymbol(")")) return new ListLiteralExpr([]);
            Expr e = ParseTernary(t);
            if (!t.PeekSymbol(",")) { t.ExpectSymbol(")"); return e; }
            List<Expr> tuple = [e];   // a comma makes it a tuple, as in Python: ('high', 'low')
            while (t.TrySymbol(","))
            {
                if (t.PeekSymbol(")")) break;
                tuple.Add(ParseTernary(t));
            }
            t.ExpectSymbol(")");
            return new ListLiteralExpr(tuple);
        }
        if (t.TrySymbol("["))
        {
            List<Expr> items = [];
            if (!t.TrySymbol("]"))
            {
                do { items.Add(ParseTernary(t)); } while (t.TrySymbol(","));
                t.ExpectSymbol("]");
            }
            return new ListLiteralExpr(items);
        }
        if (t.TrySymbol("{"))
        {
            List<(Expr Key, Expr Value)> entries = [];
            if (!t.TrySymbol("}"))
            {
                do
                {
                    if (t.PeekSymbol("}")) break;   // a trailing comma, as Python allows
                    Expr key = ParseTernary(t);
                    t.ExpectSymbol(":");
                    entries.Add((key, ParseTernary(t)));
                } while (t.TrySymbol(","));
                t.ExpectSymbol("}");
            }
            return new DictLiteralExpr(entries);
        }
        string ident = t.ReadIdent();
        return ident switch
        {
            "true" or "True" => new LiteralExpr(true),
            "false" or "False" => new LiteralExpr(false),
            "none" or "None" or "null" => new LiteralExpr(null),
            _ => new VarExpr(ident),
        };
    }
}

internal sealed class ListLiteralExpr(List<Expr> items) : Expr
{
    public IReadOnlyList<Expr> Items => items;
    public override IEnumerable<Expr> Children => items;

    public override object? Eval(JinjaEngine.Scope scope) => items.Select(e => e.Eval(scope)).ToList();
}

/// <summary>A dict literal (<c>{'low': 8, 'high': 256}</c>); keys are stringified like Jinja's, and insertion order is kept.</summary>
internal sealed class DictLiteralExpr(List<(Expr Key, Expr Value)> entries) : Expr
{
    public override IEnumerable<Expr> Children => entries.SelectMany(e => new[] { e.Key, e.Value });

    public override object? Eval(JinjaEngine.Scope scope)
    {
        Dictionary<string, object?> dict = new(entries.Count);
        foreach ((Expr key, Expr value) in entries) dict[Values.ToStr(key.Eval(scope))] = value.Eval(scope);
        return dict;
    }
}

/// <summary>Jinja <c>is</c> tests (<c>defined</c>, <c>none</c>, <c>string</c>, <c>mapping</c>, <c>iterable</c>, <c>sameas</c>, ...), with optional <c>not</c>; <c>defined</c> uses scope membership so a missing variable reads as undefined. <paramref name="argument"/> is the operand of a test that takes one.</summary>
internal sealed class IsTestExpr(Expr target, string test, bool negated, Expr? argument = null) : Expr
{
    public override IEnumerable<Expr> Children => argument is null ? [target] : [target, argument];

    /// <summary>The <see cref="BinaryExpr"/> operator a comparison test stands for (<c>x is eq y</c> is <c>x == y</c>), or null.</summary>
    public static string? ComparisonOperator(string test) => test switch
    {
        "eq" or "equalto" => "==",
        "ne" => "!=",
        "lt" or "lessthan" => "<",
        "le" => "<=",
        "gt" or "greaterthan" => ">",
        "ge" => ">=",
        "in" => "in",
        _ => null,
    };

    /// <summary>True for the non-comparison tests that read one argument after their name.</summary>
    public static bool TakesArgument(string test) => test is "sameas" or "divisibleby";

    public override object? Eval(JinjaEngine.Scope scope)
    {
        bool result = test switch
        {
            "defined" => target is VarExpr v ? scope.Has(v.GetName()) : target.Eval(scope) is not null,
            "undefined" => target is VarExpr v2 ? !scope.Has(v2.GetName()) : target.Eval(scope) is null,
            "none" => target.Eval(scope) is null,
            "string" => target.Eval(scope) is string,
            "mapping" => target.Eval(scope) is Dictionary<string, object?>,
            "iterable" => target.Eval(scope) is System.Collections.IEnumerable,
            // Python/Jinja "sequence": ordered, indexable — lists and strings, but not dicts (mappings aren't
            // sequences even though they're iterable). Gemma-4's template checks content is sequence/is string.
            "sequence" => target.Eval(scope) is List<object?> or string,
            "number" => Values.IsNum(target.Eval(scope)),
            "boolean" => target.Eval(scope) is bool,
            // Jinja2 "is true"/"is false": strict boolean identity, not truthiness — a missing/non-bool value
            // (e.g. EnableThinking left null) is neither, matching Python's `value is True`/`value is False`.
            // Qwen3's own chat template branches on `enable_thinking is false`.
            "true" => target.Eval(scope) is true,
            "false" => target.Eval(scope) is false,
            // Python identity: none and the two booleans are singletons; any other value is only the same object as itself.
            "sameas" => SameAs(target.Eval(scope), argument!.Eval(scope)),
            "divisibleby" => (long)Values.ToD(target.Eval(scope)) % (long)Values.ToD(argument!.Eval(scope)) == 0,
            _ => throw new NotSupportedException($"Jinja 'is {test}' test"),
        };
        return negated ? !result : result;
    }

    private static bool SameAs(object? a, object? b) => a is null || a is bool ? Equals(a, b) : ReferenceEquals(a, b);
}

/// <summary>Tiny tokenizer for Jinja expression source (identifiers, strings, ints, symbols, keywords).</summary>
internal sealed class Tokenizer
{
    private readonly string _s;
    private int _p;

    public Tokenizer(string s) { _s = s; _p = 0; }

    private void SkipWs() { while (_p < _s.Length && char.IsWhiteSpace(_s[_p])) _p++; }

    public void ExpectEnd() { SkipWs(); if (_p < _s.Length) throw new FormatException($"Trailing input in Jinja expr at {_p}: '{_s[_p..]}'"); }

    public bool TrySymbol(string sym)
    {
        SkipWs();
        if (_p + sym.Length <= _s.Length && string.CompareOrdinal(_s, _p, sym, 0, sym.Length) == 0)
        {
            // Avoid matching '<' when the text is '<=' etc. — caller order handles multi-char first.
            _p += sym.Length;
            return true;
        }
        return false;
    }

    public void ExpectSymbol(string sym) { if (!TrySymbol(sym)) throw new FormatException($"Expected '{sym}' in Jinja expr near {_p}."); }

    public int Save() => _p;
    public void Restore(int p) => _p = p;

    public bool PeekSymbol(string sym)
    {
        int save = _p; SkipWs();
        bool hit = _p + sym.Length <= _s.Length && string.CompareOrdinal(_s, _p, sym, 0, sym.Length) == 0;
        _p = save; return hit;
    }

    public bool TryReadIdent(out string ident)
    {
        int save = _p; SkipWs();
        if (_p < _s.Length && (char.IsLetter(_s[_p]) || _s[_p] == '_'))
        {
            int start = _p; _p++;
            while (_p < _s.Length && IsIdentChar(_s[_p])) _p++;
            ident = _s[start.._p]; return true;
        }
        _p = save; ident = string.Empty; return false;
    }

    public bool TryKeyword(string kw)
    {
        SkipWs();
        int start = _p;
        if (_p + kw.Length <= _s.Length && string.CompareOrdinal(_s, _p, kw, 0, kw.Length) == 0)
        {
            int end = _p + kw.Length;
            if (end == _s.Length || !IsIdentChar(_s[end])) { _p = end; return true; }
        }
        _p = start;
        return false;
    }

    public void ExpectKeyword(string kw) { if (!TryKeyword(kw)) throw new FormatException($"Expected keyword '{kw}' in Jinja expr near {_p}."); }

    public bool TryString(out string value)
    {
        SkipWs();
        value = string.Empty;
        if (_p >= _s.Length || (_s[_p] != '\'' && _s[_p] != '"')) return false;
        char q = _s[_p++];
        System.Text.StringBuilder sb = new();
        while (_p < _s.Length && _s[_p] != q)
        {
            if (_s[_p] == '\\' && _p + 1 < _s.Length)
            {
                _p++;
                sb.Append(_s[_p] switch { 'n' => '\n', 't' => '\t', 'r' => '\r', '\\' => '\\', '\'' => '\'', '"' => '"', char o => o });
                _p++;
            }
            else sb.Append(_s[_p++]);
        }
        if (_p >= _s.Length) throw new FormatException("Unterminated string in Jinja expr.");
        _p++; // closing quote
        value = sb.ToString();
        return true;
    }

    public bool TryNumber(out object? value, bool integerOnly = false)
    {
        SkipWs();
        value = null;
        int start = _p;
        while (_p < _s.Length && char.IsDigit(_s[_p])) _p++;
        if (_p == start) return false;
        int wholeEnd = _p;
        if (!integerOnly && _p + 1 < _s.Length && _s[_p] == '.' && char.IsAsciiDigit(_s[_p + 1]))
        {
            _p++;
            while (_p < _s.Length && char.IsAsciiDigit(_s[_p])) _p++;
        }
        if (!integerOnly && _p < _s.Length && _s[_p] is 'e' or 'E')
        {
            _p++;
            if (_p < _s.Length && _s[_p] is '+' or '-') _p++;
            while (_p < _s.Length && char.IsAsciiDigit(_s[_p])) _p++;
        }
        ReadOnlySpan<char> literal = _s.AsSpan(start, _p - start);
        value = _p == wholeEnd ? (object)long.Parse(literal, CultureInfo.InvariantCulture) : double.Parse(literal, CultureInfo.InvariantCulture);
        return true;
    }

    public string ReadIdent()
    {
        SkipWs();
        int start = _p;
        if (_p < _s.Length && (char.IsLetter(_s[_p]) || _s[_p] == '_')) _p++;
        else throw new FormatException($"Expected identifier in Jinja expr near {_p}: '{_s[_p..]}'");
        while (_p < _s.Length && IsIdentChar(_s[_p])) _p++;
        return _s[start.._p];
    }

    private static bool IsIdentChar(char c) => char.IsLetterOrDigit(c) || c == '_';

}
