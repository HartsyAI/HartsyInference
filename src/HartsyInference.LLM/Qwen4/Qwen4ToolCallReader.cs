using System.Buffers;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;
using HartsyInference.LLM.ChatTemplates;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads a Qwen4 tool-call body (<c>&lt;function=name&gt;</c> with one <c>&lt;parameter=key&gt;</c> block per argument), as the reference's
/// <c>parse_assistant_response_ids</c> does, into OpenAI-style JSON arguments. A parameter whose offered schema admits a string keeps its text; any
/// other value is read as JSON and stays text when it does not parse (the reference's rule when no schema is known).</summary>
public sealed partial class Qwen4ToolCallReader
{
    // Arguments are API JSON, not HTML: non-ASCII text and quotes stay readable instead of becoming \u escapes.
    private static readonly JsonWriterOptions ArgumentWriterOptions = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private readonly IReadOnlyDictionary<string, IReadOnlyDictionary<string, bool>> _stringParameters;

    /// <param name="tools">The tools the prompt offered; their schemas decide which values are raw text. Null reads every value as JSON when it parses.</param>
    public Qwen4ToolCallReader(IReadOnlyList<ToolSpec>? tools) => _stringParameters = ToolSchema.StringParameters(tools);

    /// <summary>Reads <paramref name="body"/>, the decoded text between <c>&lt;tool_call&gt;</c> and <c>&lt;/tool_call&gt;</c>. Matches the reference's
    /// <c>_TOOLCALL_RE</c> and <c>_PARAMETER_RE</c>; a repeated parameter keeps its first position and takes its last value, as a Python dict does.</summary>
    public bool TryRead(string body, out string name, out string arguments, out string error)
    {
        ArgumentNullException.ThrowIfNull(body);
        name = arguments = error = "";
        Match call = CallRegex().Match(body);
        if (!call.Success)
        {
            error = "a Qwen4 tool call whose body is not <function=…> markup";
            return false;
        }
        name = call.Groups["name"].Value;
        if (name.Length == 0)
        {
            error = "a Qwen4 tool call with an empty function name";
            return false;
        }
        // The name is not checked against the offered tools, as in the reference; only the schema lookup misses for an unknown one.
        IReadOnlyDictionary<string, bool>? schema = _stringParameters.GetValueOrDefault(name);
        List<string> keys = [];
        Dictionary<string, string> values = new(StringComparer.Ordinal);
        foreach (Match p in ParameterRegex().Matches(call.Groups["body"].Value))
        {
            string key = p.Groups["key"].Value;
            if (!values.ContainsKey(key)) keys.Add(key);
            values[key] = p.Groups["value"].Value;
        }
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter json = new(buffer, ArgumentWriterOptions))
        {
            json.WriteStartObject();
            foreach (string key in keys)
            {
                json.WritePropertyName(key);
                string raw = values[key];
                bool isString = schema is not null && schema.TryGetValue(key, out bool s) && s;
                if (!isString && TryParseJson(raw, out JsonDocument? doc))
                {
                    using (doc) doc.RootElement.WriteTo(json);
                }
                else
                {
                    json.WriteStringValue(raw);
                }
            }
            json.WriteEndObject();
        }
        arguments = Encoding.UTF8.GetString(buffer.WrittenSpan);
        return true;
    }

    /// <summary>The function name at the start of a call body that never closed, once its <c>&lt;function=…&gt;</c> header was written in
    /// full; null before.</summary>
    public static string? ReadOpenCallName(string body)
    {
        ArgumentNullException.ThrowIfNull(body);
        Match header = HeaderRegex().Match(body);
        return header.Success && header.Groups["name"].Value.Length > 0 ? header.Groups["name"].Value : null;
    }

    private static bool TryParseJson(string raw, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out JsonDocument? doc)
    {
        doc = null;
        if (raw.Trim().Length == 0) return false;
        try
        {
            doc = JsonDocument.Parse(raw);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    // The reference full-matches "<tool_call>" + body + "</tool_call>"; the markers are control ids here, so the body alone is matched.
    [GeneratedRegex(@"\A\r?\n<function=(?<name>.*?)>\r?\n(?<body>.*?)</function>\r?\n\z", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    private static partial Regex CallRegex();

    [GeneratedRegex(@"\A\r?\n<function=(?<name>[^>\r\n]*)>", RegexOptions.CultureInvariant)]
    private static partial Regex HeaderRegex();

    [GeneratedRegex(@"(?:\A|\r?\n)<parameter=(?<key>.*?)>\r?\n(?<value>.*?)\r?\n</parameter>", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    private static partial Regex ParameterRegex();
}
