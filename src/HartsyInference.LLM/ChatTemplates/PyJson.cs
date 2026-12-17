using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Json;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>Parse and serialize JSON exactly like Python's <c>json.loads</c> / <c>json.dumps(ensure_ascii=False)</c> so rendered prompts match the reference byte for byte.</summary>
internal static class PyJson
{
    /// <summary>Parses JSON text into <see cref="PyJsonObject"/>, <see cref="List{Object}"/>, string, bool, null, BigInteger or double.</summary>
    public static object? Parse(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        return Convert(doc.RootElement);
    }

    /// <summary>Serializes a parsed value with Python's default separators (", " and ": ").</summary>
    public static string Dump(object? value)
    {
        StringBuilder sb = new();
        Write(sb, value);
        return sb.ToString();
    }

    private static object? Convert(JsonElement el)
    {
        switch (el.ValueKind)
        {
            case JsonValueKind.Object:
                PyJsonObject obj = new();
                foreach (JsonProperty p in el.EnumerateObject()) obj[p.Name] = Convert(p.Value);
                return obj;
            case JsonValueKind.Array:
                List<object?> list = new(el.GetArrayLength());
                foreach (JsonElement item in el.EnumerateArray()) list.Add(Convert(item));
                return list;
            case JsonValueKind.String:
                return el.GetString();
            case JsonValueKind.True:
                return true;
            case JsonValueKind.False:
                return false;
            case JsonValueKind.Number:
                return ConvertNumber(el.GetRawText());
            default:
                return null;
        }
    }

    // Python treats a token with no '.', 'e' or 'E' as an arbitrary-precision int, everything else as a float.
    private static object ConvertNumber(string raw)
    {
        if (raw.AsSpan().IndexOfAny('.', 'e', 'E') < 0) return BigInteger.Parse(raw, CultureInfo.InvariantCulture);
        return double.Parse(raw, NumberStyles.Float, CultureInfo.InvariantCulture);
    }

    private static void Write(StringBuilder sb, object? value)
    {
        switch (value)
        {
            case null: sb.Append("null"); break;
            case bool b: sb.Append(b ? "true" : "false"); break;
            case string s: WriteString(sb, s); break;
            case BigInteger n: sb.Append(n.ToString(CultureInfo.InvariantCulture)); break;
            case double d: sb.Append(PythonJson.FloatRepr(d)); break;
            case PyJsonObject obj: WriteObject(sb, obj); break;
            case List<object?> list: WriteArray(sb, list); break;
            default: throw new ArgumentException($"Cannot serialize {value.GetType().Name} to JSON.");
        }
    }

    private static void WriteObject(StringBuilder sb, PyJsonObject obj)
    {
        sb.Append('{');
        for (int i = 0; i < obj.Keys.Count; i++)
        {
            if (i > 0) sb.Append(", ");
            WriteString(sb, obj.Keys[i]);
            sb.Append(": ");
            Write(sb, obj[obj.Keys[i]]);
        }
        sb.Append('}');
    }

    private static void WriteArray(StringBuilder sb, List<object?> list)
    {
        sb.Append('[');
        for (int i = 0; i < list.Count; i++)
        {
            if (i > 0) sb.Append(", ");
            Write(sb, list[i]);
        }
        sb.Append(']');
    }

    private static void WriteString(StringBuilder sb, string s) => PythonJson.WriteString(sb, s);
}
