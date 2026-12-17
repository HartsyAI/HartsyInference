using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.ModelAssets.Json;

namespace HartsyInference.Engine.Features;

/// <summary>The box half of FLUX.3's prompt upsampling, ported from BFL's <c>src/flux3/bbox.py</c> (bfc8889): how a box table is handed to
/// the upsampler, and how the caller's boxes are put back over its answer. Rows are <c>{"id", "bbox", "desc"}</c> or
/// <c>{"id", "from", "src_bbox", "tgt_bbox", "desc"}</c> on the 0–1000 grid.</summary>
public static class Flux3BoxTable
{
    /// <summary>The overlap at which an answer's row counts as the caller's box under another id.</summary>
    private const double SameBoxOverlap = 0.9;

    private static readonly string[] BoxNames = ["bbox", "tgt_bbox", "src_bbox"];

    /// <summary>Whether <paramref name="prompt"/> is already an upsampler's answer: it ends in a box table and cites every row as
    /// <c>&lt;id&gt;</c>. Such a prompt goes to the image model as it is.</summary>
    public static bool IsFinished(string prompt) =>
        LayoutPromptBuilder.TrySplitWrittenTable(prompt, out string caption, out string table)
        && Rows(table).All(row => caption.Contains($"<{Id(row)}>", StringComparison.Ordinal));

    /// <summary>The upsampler's user text for <paramref name="prompt"/> with locked boxes.</summary>
    public static string UpsamplingInput(string prompt, string table)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        return $"ORIGINAL PROMPT:\n{prompt.Trim()}\n\n"
            + "LOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at "
            + "the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, "
            + $"provenance value, null, and coordinate exactly:\n{Dump([.. Rows(table)])}";
    }

    /// <summary>The answer with the caller's boxes re-imposed. A row that re-plans a locked box under its own id takes the locked id, in the
    /// rows and in the caption's citations. Locked rows keep their boxes and take the answer's description; the answer's own rows follow when
    /// they are well formed and cited.</summary>
    public static string Reconcile(string answer, string table)
    {
        ArgumentNullException.ThrowIfNull(answer);
        List<JsonObject> locked = [.. Rows(table)];
        (string caption, List<JsonNode?> rows) = SplitAnswer(answer);
        HashSet<string> lockedIds = [.. locked.Select(Id)];
        HashSet<string?> answerIds = [.. rows.OfType<JsonObject>().Select(TextId)];
        Dictionary<string, string> renamed = new(StringComparer.Ordinal);
        foreach (JsonObject row in locked)
        {
            if (answerIds.Contains(Id(row)) || FirstBox(row) is not { } box)
                continue;
            foreach (JsonObject candidate in rows.OfType<JsonObject>())
            {
                if (TextId(candidate) is not { } id || renamed.ContainsKey(id) || lockedIds.Contains(id))
                    continue;
                if (FirstBox(candidate) is { } planned && Overlap(planned, box) >= SameBoxOverlap)
                {
                    renamed[id] = Id(row);
                    break;
                }
            }
        }
        foreach (JsonObject row in rows.OfType<JsonObject>())
        {
            if (TextId(row) is { } id && renamed.TryGetValue(id, out string? lockedId))
                row["id"] = lockedId;
        }
        foreach ((string old, string current) in renamed)
            caption = caption.Replace($"<{old}>", $"<{current}>", StringComparison.Ordinal);

        Dictionary<string, JsonObject> byId = new(StringComparer.Ordinal);
        foreach (JsonObject row in rows.OfType<JsonObject>())
        {
            if (TextId(row) is { } id) byId[id] = row;
        }
        List<JsonObject> result = [];
        foreach (JsonObject row in locked)
        {
            JsonObject kept = (JsonObject)row.DeepClone();
            string? described = byId.TryGetValue(Id(row), out JsonObject? match) ? Text(match["desc"])?.Trim() : null;
            kept["desc"] = string.IsNullOrEmpty(described) ? Text(row["desc"]) ?? "" : described;
            result.Add(kept);
        }
        foreach (JsonObject row in rows.OfType<JsonObject>())
        {
            if (Added(row, caption) is { } added && !result.Exists(r => Id(r) == Id(added)))
                result.Add(added);
        }
        return $"{caption} {Dump(result)}";
    }

    private static IEnumerable<JsonObject> Rows(string table) => JsonNode.Parse(table)!.AsArray().Select(row => row!.AsObject());

    /// <summary><c>bbox.split</c>: the caption, and the rows of the last JSON list the answer ends in (none when it ends in none).</summary>
    private static (string Caption, List<JsonNode?> Rows) SplitAnswer(string answer)
    {
        for (int start = answer.LastIndexOf('['); start >= 0; start = start == 0 ? -1 : answer.LastIndexOf('[', start - 1))
        {
            try
            {
                if (JsonNode.Parse(answer[start..]) is JsonArray list)
                    return (answer[..start].TrimEnd(), [.. list]);
            }
            catch (JsonException)
            {
                // A bracket inside a description or the caption; keep looking further left.
            }
        }
        return (answer.Trim(), []);
    }

    /// <summary><c>valid_added</c>: a row of the answer's own, reduced to its known fields, or null when it is malformed or uncited.</summary>
    private static JsonObject? Added(JsonObject row, string caption)
    {
        if (TextId(row) is not { } id || !LayoutPromptBuilder.IsRowId(id) || !caption.Contains($"<{id}>", StringComparison.Ordinal)
            || Text(row["desc"])?.Trim() is not { Length: > 0 } description)
        {
            return null;
        }
        if (Box(row["bbox"]) is { } box)
            return new JsonObject { ["id"] = id, ["bbox"] = Array(box), ["desc"] = description };
        double[]? source = Box(row["src_bbox"]), target = Box(row["tgt_bbox"]);
        string? origin = Text(row["from"]);
        bool wellFormed = (row["src_bbox"] is null || source is not null) && (row["tgt_bbox"] is null || target is not null)
            && (source is not null || target is not null) && origin is not null
            && (origin == "target" ? source is null : source is not null && IsReferenceName(origin));
        return !wellFormed ? null : new JsonObject
        {
            ["id"] = id, ["from"] = origin, ["src_bbox"] = source is null ? null : Array(source),
            ["tgt_bbox"] = target is null ? null : Array(target), ["desc"] = description,
        };
    }

    private static bool IsReferenceName(string name)
    {
        const string prefix = "ref_image_";
        return name.StartsWith(prefix, StringComparison.Ordinal) && name.Length > prefix.Length && name.AsSpan(prefix.Length).IndexOfAnyExceptInRange('0', '9') < 0;
    }

    private static double[]? FirstBox(JsonObject row)
    {
        foreach (string name in BoxNames)
        {
            if (row[name] is { } box) return Box(box);
        }
        return null;
    }

    private static double[]? Box(JsonNode? node)
    {
        if (node is not JsonArray { Count: 4 } array)
            return null;
        double[] edges = new double[4];
        for (int i = 0; i < edges.Length; i++)
        {
            if (array[i] is not JsonValue value || !value.TryGetValue(out edges[i]))
                return null;
        }
        return LayoutPromptBuilder.TryReadGridBox(edges[0], edges[1], edges[2], edges[3], out double[] box) ? box : null;
    }

    private static JsonArray Array(double[] box) => [.. box.Select(edge => (JsonNode)edge)];

    private static double Overlap(double[] a, double[] b)
    {
        double inter = Math.Max(0, Math.Min(a[2], b[2]) - Math.Max(a[0], b[0])) * Math.Max(0, Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]));
        double union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
        return union > 0 ? inter / union : 0;
    }

    private static string Id(JsonObject row) => TextId(row) ?? throw new ArgumentException("A locked box row has no id.", nameof(row));

    private static string? TextId(JsonObject row) => Text(row["id"]);

    private static string? Text(JsonNode? node) => node is JsonValue value && value.TryGetValue(out string? text) ? text : null;

    /// <summary>Python's <c>json.dumps(rows, ensure_ascii=False)</c>: a space after every comma and colon.</summary>
    private static string Dump(IReadOnlyList<JsonObject> rows)
    {
        StringBuilder text = new();
        Write(text, new JsonArray([.. rows.Select(row => row.DeepClone())]));
        return text.ToString();
    }

    private static void Write(StringBuilder text, JsonNode? node)
    {
        switch (node)
        {
            case null:
                text.Append("null");
                break;
            case JsonArray array:
                text.Append('[');
                for (int i = 0; i < array.Count; i++)
                {
                    if (i > 0) text.Append(", ");
                    Write(text, array[i]);
                }
                text.Append(']');
                break;
            case JsonObject value:
                text.Append('{');
                bool first = true;
                foreach ((string name, JsonNode? field) in value)
                {
                    if (!first) text.Append(", ");
                    first = false;
                    PythonJson.WriteString(text, name);
                    text.Append(": ");
                    Write(text, field);
                }
                text.Append('}');
                break;
            default:
                if (Text(node) is { } literal)
                    PythonJson.WriteString(text, literal);
                else
                    text.Append(node.ToJsonString());
                break;
        }
    }
}
