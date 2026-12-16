using System.Globalization;
using System.Text;
using System.Text.Json;

namespace HartsyInference.LLM.Decision;

/// <summary>Renders JSON the way Python's <c>json.dumps(ensure_ascii=False, ...)</c> does, because the exact characters are what get
/// tokenized. Clef uses <c>separators=(",", ":"), sort_keys=True</c> (<see cref="Render"/>); Nemotron Decision uses the defaults, <c>", "</c> and
/// <c>": "</c> in request order (<see cref="Dumps"/>).</summary>
internal static class PythonJson
{
    /// <summary>A string is used as is; anything else is serialized canonically.</summary>
    internal static string Render(JsonElement value)
    {
        if (value.ValueKind == JsonValueKind.String)
        {
            return value.GetString()!;
        }
        StringBuilder sb = new();
        Write(sb, value, ",", ":", sortKeys: true);
        return sb.ToString();
    }

    /// <summary>Refuses an object that names a key twice, at any depth. Python's <c>json.loads</c> keeps the last value of a repeated key and <see cref="JsonDocument"/> keeps both, so a
    /// request with a repeated key would render another prompt than the reference does, and write the key twice in the answer.</summary>
    /// <exception cref="ArgumentException">A key is repeated.</exception>
    internal static void RejectDuplicateKeys(JsonElement value)
    {
        List<string> path = [];
        if (FindDuplicate(value, path, out string? key)) throw new ArgumentException($"{string.Join(string.Empty, path)} names the key '{key}' twice; a JSON object must not repeat a key");
    }

    /// <summary>Walks the value; <paramref name="path"/> is filled (request, .name, [index]) only along the way down to a repeated key, so a request without one builds no strings.</summary>
    private static bool FindDuplicate(JsonElement value, List<string> path, out string? key)
    {
        key = null;
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                HashSet<string> seen = new(StringComparer.Ordinal);
                foreach (JsonProperty p in value.EnumerateObject())
                {
                    if (!seen.Add(p.Name))
                    {
                        path.Insert(0, "request");
                        key = p.Name;
                        return true;
                    }
                    if (FindDuplicate(p.Value, path, out key))
                    {
                        path.Insert(1, "." + p.Name);
                        return true;
                    }
                }
                return false;
            case JsonValueKind.Array:
                int index = 0;
                foreach (JsonElement item in value.EnumerateArray())
                {
                    if (FindDuplicate(item, path, out key))
                    {
                        path.Insert(1, $"[{index}]");
                        return true;
                    }
                    index++;
                }
                return false;
            default:
                return false;
        }
    }

    /// <summary><c>json.dumps(value, ensure_ascii=False)</c>: <c>", "</c> and <c>": "</c> separators, keys in request order. A string is quoted.</summary>
    internal static string Dumps(JsonElement value)
    {
        StringBuilder sb = new();
        Write(sb, value, ", ", ": ", sortKeys: false);
        return sb.ToString();
    }

    private static void Write(StringBuilder sb, JsonElement value, string itemSeparator, string keySeparator, bool sortKeys)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                List<JsonProperty> props = [.. value.EnumerateObject()];
                if (sortKeys)
                {
                    props.Sort((a, b) => string.CompareOrdinal(a.Name, b.Name));
                }
                sb.Append('{');
                for (int i = 0; i < props.Count; i++)
                {
                    if (i > 0)
                    {
                        sb.Append(itemSeparator);
                    }
                    WriteString(sb, props[i].Name);
                    sb.Append(keySeparator);
                    Write(sb, props[i].Value, itemSeparator, keySeparator, sortKeys);
                }
                sb.Append('}');
                break;
            case JsonValueKind.Array:
                sb.Append('[');
                bool first = true;
                foreach (JsonElement item in value.EnumerateArray())
                {
                    if (!first)
                    {
                        sb.Append(itemSeparator);
                    }
                    first = false;
                    Write(sb, item, itemSeparator, keySeparator, sortKeys);
                }
                sb.Append(']');
                break;
            case JsonValueKind.String:
                WriteString(sb, value.GetString()!);
                break;
            case JsonValueKind.Number:
                sb.Append(Number(value.GetRawText()));
                break;
            case JsonValueKind.True:
                sb.Append("true");
                break;
            case JsonValueKind.False:
                sb.Append("false");
                break;
            default:
                sb.Append("null");
                break;
        }
    }

    /// <summary>Writes <paramref name="value"/> as a JSON string literal, escaping what Python escapes.</summary>
    internal static void WriteString(StringBuilder sb, string value)
    {
        sb.Append('"');
        foreach (char c in value)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                default:
                    if (c < 0x20)
                    {
                        sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        sb.Append(c);
                    }
                    break;
            }
        }
        sb.Append('"');
    }

    private static string Number(string raw)
    {
        if (raw.AsSpan().IndexOfAny('.', 'e', 'E') < 0)
        {
            return raw;
        }
        return PythonFloat(double.Parse(raw, CultureInfo.InvariantCulture));
    }

    /// <summary>Python's <c>repr(float)</c>: shortest round-trip digits, scientific form outside 1e-4 .. 1e16.</summary>
    internal static string PythonFloat(double d)
    {
        if (double.IsNaN(d))
        {
            return "NaN";
        }
        if (double.IsInfinity(d))
        {
            return d > 0 ? "Infinity" : "-Infinity";
        }
        if (d == 0)
        {
            return double.IsNegative(d) ? "-0.0" : "0.0";
        }
        string r = Math.Abs(d).ToString("E16", CultureInfo.InvariantCulture);
        for (int digits = 1; digits <= 17; digits++)
        {
            string candidate = Math.Abs(d).ToString("E" + (digits - 1), CultureInfo.InvariantCulture);
            if (double.Parse(candidate, CultureInfo.InvariantCulture) == Math.Abs(d))
            {
                r = candidate;
                break;
            }
        }
        int e = r.IndexOf('E');
        string mantissa = r[..e].Replace(".", string.Empty);
        int exp = int.Parse(r[(e + 1)..], CultureInfo.InvariantCulture);
        mantissa = mantissa.TrimEnd('0');
        if (mantissa.Length == 0)
        {
            mantissa = "0";
        }
        string sign = d < 0 ? "-" : string.Empty;
        if (exp < -4 || exp >= 16)
        {
            string body = mantissa.Length == 1 ? mantissa : mantissa[0] + "." + mantissa[1..];
            return $"{sign}{body}e{(exp < 0 ? '-' : '+')}{Math.Abs(exp):00}";
        }
        if (exp >= 0)
        {
            string intPart = mantissa.Length > exp + 1 ? mantissa[..(exp + 1)] : mantissa.PadRight(exp + 1, '0');
            string frac = mantissa.Length > exp + 1 ? mantissa[(exp + 1)..] : "0";
            return $"{sign}{intPart}.{frac}";
        }
        return $"{sign}0.{new string('0', -exp - 1)}{mantissa}";
    }
}
