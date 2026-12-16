using System.Text;
using System.Text.Json;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// The Qwen4 chat protocol: system, user, assistant (reasoning, content, tool calls) and tool turns, the tools block,
/// reasoning effort, <c>preserve_thinking</c>, tool-result reordering and the generation prompt. Port of <c>encoding_qwen4.py</c>
/// (Qwen/Qwen4-35B-A3B), which tokenizes each segment on its own. Scaffolding segments recognise control tokens; data
/// segments (message text, tool schemas, tool-call bodies) never do, so data cannot inject a turn. Video and audio are refused by name.
/// </summary>
public static class Qwen4ChatEncoder
{
    /// <summary>The pre-tokenizer of the Qwen4 BPE (tiktoken's <c>pat_str</c>, in .NET regex syntax).</summary>
    public const string PreTokenPattern =
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)" +
        @"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+" +
        @"|\p{N}" +
        @"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" +
        @"|\s*[\r\n]+" +
        @"|\s+(?!\S)" +
        @"|\s+";

    /// <summary>The control tokens the protocol uses (the reference's known specials), as (literal, id).</summary>
    public static readonly (string Token, int Id)[] Specials =
    [
        ("<|endoftext|>", 248044),
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
        ("<tool_call>", 248058),
        ("</tool_call>", 248059),
        ("<think>", 248068),
        ("</think>", 248069),
    ];

    /// <summary>Literal that opens a tool call.</summary>
    public const string ToolCallOpen = "<tool_call>";

    /// <summary>Literal that closes a tool call.</summary>
    public const string ToolCallClose = "</tool_call>";

    private const string ImStart = "<|im_start|>", ImEnd = "<|im_end|>", ThinkOpen = "<think>", ThinkClose = "</think>";

    private static readonly string[] Efforts = ["xhigh", "high", "low", "off"];

    /// <summary>The three control ids an image run is framed by: <c>&lt;|vision_start|&gt;</c>, the placeholder, <c>&lt;|vision_end|&gt;</c>.</summary>
    public readonly record struct VisionLayout(int VisionStart, int ImagePad, int VisionEnd);

    /// <summary>One piece of a message's content: a text run (<paramref name="Text"/> set), or an image of <paramref name="ImageTokens"/> placeholders.</summary>
    public readonly record struct Piece(string? Text, int ImageTokens = 0);

    /// <summary>One tool call of an assistant turn. <paramref name="Arguments"/> is the OpenAI JSON text (an object, or a list of objects); null or blank is no arguments.</summary>
    public sealed record ToolCall(string? Id, string Name, string? Arguments);

    /// <summary>One message. <paramref name="Reasoning"/> is the assistant's reasoning, when it has any. <paramref name="Pieces"/>, when set,
    /// replaces <paramref name="Content"/> and interleaves text and image runs (user turns only).</summary>
    public sealed record Message(string Role, string? Content, string? Reasoning = null, IReadOnlyList<Piece>? Pieces = null)
    {
        /// <summary>The calls an assistant turn made, rendered after its content.</summary>
        public IReadOnlyList<ToolCall>? ToolCalls { get; init; }

        /// <summary>The call a tool turn answers; matched against the preceding assistant's call ids to order a run of results.</summary>
        public string? ToolCallId { get; init; }
    }

    /// <summary>A rendered segment: its text, and whether control tokens in it are recognised. <paramref name="RawIds"/>, when set, is the segment's
    /// token ids as they are (an image run's placeholders), and <paramref name="Text"/> is then only for the rendered text.</summary>
    public readonly record struct Segment(string Text, bool AllowSpecial, int[]? RawIds = null);

    /// <summary>Builds the segments of a conversation, as <c>Qwen4ChatEncoder.encode</c> does.</summary>
    /// <param name="tools">The offered tools as JSON text: OpenAI <c>{"type":"function","function":{…}}</c>, a <c>{"function":{…}}</c> wrapper, or a bare
    /// function schema. They are rendered with Python's <c>json.dumps</c> layout, in the given key order.</param>
    /// <param name="preserveThinking">False drops the reasoning of assistant turns before the last user turn.</param>
    /// <param name="vision">The image control ids, when the conversation may carry images; null refuses image pieces.</param>
    /// <exception cref="ArgumentException">An unknown role or effort, a tool spec that is not an object, or tool-call arguments that are not a JSON object.</exception>
    /// <exception cref="NotSupportedException">An image piece outside a user turn, or without a vision layout.</exception>
    public static IReadOnlyList<Segment> Encode(IReadOnlyList<Message> messages, string reasoningEffort = "high", bool addGenerationPrompt = false,
        bool preserveThinking = true, IReadOnlyList<string>? tools = null, VisionLayout? vision = null)
    {
        ArgumentNullException.ThrowIfNull(messages);
        if (Array.IndexOf(Efforts, reasoningEffort) < 0)
            throw new ArgumentException($"Unsupported reasoning_effort '{reasoningEffort}'.", nameof(reasoningEffort));
        List<string> toolSchemas = NormalizeTools(tools);

        List<Segment> segs = [];
        // The reference inserts the effort instruction as a leading system turn for every effort level; with tools, that turn carries the tools block.
        Message[] all = [new Message("system", $"Reasoning effort is set to {reasoningEffort}."), .. NormalizeMessages(messages, preserveThinking)];
        for (int index = 0; index < all.Length; index++)
        {
            Message m = all[index];
            string role = m.Role;
            switch (role)
            {
                case "system":
                case "user":
                case "tool":
                    Sp(segs, $"{ImStart}{role}\n");
                    RenderContent(segs, m, vision);
                    if (index == 0 && toolSchemas.Count > 0)
                    {
                        if (!string.IsNullOrEmpty(m.Content)) Sp(segs, "\n\n");
                        RenderTools(segs, toolSchemas);
                    }
                    // A tool turn's call id is not rendered: the reference uses it only to order the results.
                    Sp(segs, role == "tool" ? $"\n{ImEnd}\n" : $"{ImEnd}\n");
                    break;
                case "assistant":
                    // An assistant turn renders its Content only, so pieces (images) would be dropped silently: refuse them by name.
                    if (m.Pieces is not null && m.Pieces.Any(p => p.Text is null))
                        throw new NotSupportedException("Qwen4 image input is built in user turns only; an assistant image piece is refused by name.");
                    RenderAssistant(segs, m);
                    break;
                default:
                    throw new ArgumentException($"Unsupported message role '{role}'.", nameof(messages));
            }
        }

        if (addGenerationPrompt)
        {
            Sp(segs, $"{ImStart}assistant\n");
            Sp(segs, ThinkOpen);
            if (reasoningEffort == "off") Sp(segs, ThinkClose);
        }
        return segs;
    }

    /// <summary>The rendered text, the concatenation of the segments.</summary>
    public static string RenderText(IReadOnlyList<Segment> segments) => string.Concat(segments.Select(s => s.Text));

    /// <summary>Token ids of a conversation: each segment is tokenized on its own, as the reference does.</summary>
    public static int[] Tokenize(IReadOnlyList<Segment> segments, ILlmTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        List<int> ids = [];
        foreach (Segment s in segments) ids.AddRange(TokenizeSegment(s, tokenizer));
        return [.. ids];
    }

    private static void RenderAssistant(List<Segment> segs, Message m)
    {
        Sp(segs, $"{ImStart}assistant\n");
        string content = PyStrip(m.Content ?? "");
        string reasoning = PyStrip(m.Reasoning ?? "");
        Sp(segs, ThinkOpen);
        Dt(segs, reasoning);
        Sp(segs, ThinkClose);
        Dt(segs, content);
        foreach (ToolCall call in m.ToolCalls ?? [])
        {
            // The control tokens bound the call; the whole body is one data segment, so its ids match tokenizing the rendered text in one run.
            Sp(segs, $"{ToolCallOpen}\n");
            Dt(segs, ToolCallBody(call));
            Sp(segs, ToolCallClose);
        }
        Sp(segs, ImEnd);
        Sp(segs, "\n");
    }

    /// <summary>A system, user or tool turn's content: its text, or its text and image pieces in order (images in user turns only).</summary>
    private static void RenderContent(List<Segment> segs, Message m, VisionLayout? vision)
    {
        if (m.Pieces is null)
        {
            Dt(segs, m.Content ?? "");
            return;
        }
        foreach (Piece p in m.Pieces)
        {
            if (p.Text is not null) { Dt(segs, p.Text); continue; }
            if (m.Role != "user") throw new NotSupportedException($"Qwen4 image input is built in user turns only; a {m.Role} image piece is refused by name.");
            if (vision is not { } v) throw new NotSupportedException("This conversation has no vision layout, so an image piece is refused.");
            if (p.ImageTokens < 1) throw new ArgumentException("An image run needs at least one placeholder.", nameof(m));
            Raw(segs, [v.VisionStart, .. Enumerable.Repeat(v.ImagePad, p.ImageTokens), v.VisionEnd]);
        }
    }

    /// <summary>The tools block of the first system turn: fixed prose and the call-format example (scaffolding), each schema as data.</summary>
    private static void RenderTools(List<Segment> segs, List<string> schemas)
    {
        Sp(segs, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        foreach (string schema in schemas)
        {
            Dt(segs, schema);
            Sp(segs, "\n");
        }
        Sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        Sp(segs, $"{ToolCallOpen}\n");
        Dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        Sp(segs, ToolCallClose);
    }

    /// <summary>Each tool as the reference's <c>_normalize_tools</c> wraps it, dumped with Python's <c>json.dumps(ensure_ascii=False)</c> layout.</summary>
    private static List<string> NormalizeTools(IReadOnlyList<string>? tools)
    {
        List<string> schemas = [];
        foreach (string json in tools ?? [])
        {
            if (PyJson.Parse(json) is not PyJsonObject tool) throw new ArgumentException("A Qwen4 tool spec must be a JSON object.", nameof(tools));
            if (tool.GetOrNull("type") is "function" && tool.ContainsKey("function"))
            {
                schemas.Add(PyJson.Dump(tool));
                continue;
            }
            PyJsonObject wrapped = new() { ["type"] = "function" };
            wrapped["function"] = tool.ContainsKey("function") ? tool["function"] : tool;
            schemas.Add(PyJson.Dump(wrapped));
        }
        return schemas;
    }

    /// <summary>The reference's <c>normalize_messages</c>: developer turns become system turns, roles are checked, reasoning before the last user
    /// turn is dropped when thinking is not preserved, and each run of tool results is put in the order of the calls it answers.</summary>
    private static List<Message> NormalizeMessages(IReadOnlyList<Message> messages, bool preserveThinking)
    {
        List<Message> msgs = new(messages.Count);
        foreach (Message m in messages)
        {
            string role = m.Role == "developer" ? "system" : m.Role;
            if (role is not ("system" or "user" or "assistant" or "tool"))
                throw new ArgumentException($"Unsupported message role '{m.Role}'.", nameof(messages));
            msgs.Add(role == m.Role ? m : m with { Role = role });
        }
        if (!preserveThinking)
        {
            // A tool or system turn does not start a new task; with no user turn every reasoning is kept.
            int lastUser = msgs.FindLastIndex(m => m.Role == "user");
            for (int i = 0; i < lastUser; i++)
            {
                if (msgs[i].Role == "assistant") msgs[i] = msgs[i] with { Reasoning = null };
            }
        }
        return ReorderToolResults(msgs);
    }

    /// <summary>Sorts each run of consecutive tool turns into the call order of the last assistant turn, matched by call id. A run with a missing or
    /// unknown id keeps its order, as the reference's <c>_reorder_tool_results</c> does; positions count every call, and a repeated id keeps its first.</summary>
    private static List<Message> ReorderToolResults(List<Message> messages)
    {
        List<Message> ordered = new(messages.Count);
        Dictionary<string, int> callPosition = new(StringComparer.Ordinal);
        int i = 0;
        while (i < messages.Count)
        {
            Message m = messages[i];
            if (m.Role != "tool")
            {
                if (m.Role == "assistant")
                {
                    callPosition.Clear();
                    IReadOnlyList<ToolCall> calls = m.ToolCalls ?? [];
                    for (int c = 0; c < calls.Count; c++)
                    {
                        if (calls[c].Id is { } id) callPosition.TryAdd(id, c + 1);
                    }
                }
                ordered.Add(m);
                i++;
                continue;
            }
            List<(int Position, int Offset, Message Message)> run = [];
            bool unresolved = false;
            for (; i < messages.Count && messages[i].Role == "tool"; i++)
            {
                Message tool = messages[i];
                int position = tool.ToolCallId is { } id && callPosition.TryGetValue(id, out int p) ? p : 0;
                unresolved |= position == 0;
                run.Add((position, run.Count, tool));
            }
            if (!unresolved) run.Sort(static (a, b) => a.Position != b.Position ? a.Position.CompareTo(b.Position) : a.Offset.CompareTo(b.Offset));
            foreach ((_, _, Message tool) in run) ordered.Add(tool);
        }
        return ordered;
    }

    /// <summary>The XML-ish body of one call: <c>&lt;function=name&gt;</c>, one <c>&lt;parameter=key&gt;</c> block per argument (strings verbatim, anything else as
    /// Python JSON), <c>&lt;/function&gt;</c>.</summary>
    private static string ToolCallBody(ToolCall call)
    {
        StringBuilder body = new();
        body.Append("<function=").Append(call.Name).Append(">\n");
        foreach ((string key, object? value) in ArgumentPairs(call))
            body.Append("<parameter=").Append(key).Append(">\n").Append(value as string ?? PyJson.Dump(value)).Append("\n</parameter>\n");
        body.Append("</function>\n");
        return body.ToString();
    }

    /// <summary>The reference's <c>_normalize_arguments</c> in strict mode: a JSON object's items, or the items of each object in a JSON list, in order.</summary>
    /// <exception cref="ArgumentException">The arguments are not valid JSON, or not an object or a list of objects.</exception>
    private static List<(string Key, object? Value)> ArgumentPairs(ToolCall call)
    {
        List<(string, object?)> pairs = [];
        string text = PyStrip(call.Arguments ?? "");
        if (text.Length == 0) return pairs;
        object? parsed;
        try
        {
            parsed = PyJson.Parse(text);
        }
        catch (JsonException ex)
        {
            throw new ArgumentException($"Qwen4 tool call '{call.Name}' has arguments that are not valid JSON: {ex.Message}", nameof(call), ex);
        }
        if (parsed is PyJsonObject obj)
        {
            foreach (string key in obj.Keys) pairs.Add((key, obj[key]));
            return pairs;
        }
        if (parsed is List<object?> list)
        {
            foreach (object? item in list)
            {
                if (item is not PyJsonObject part) throw new ArgumentException($"Qwen4 tool call '{call.Name}': a list of arguments must hold objects only.", nameof(call));
                foreach (string key in part.Keys) pairs.Add((key, part[key]));
            }
            return pairs;
        }
        throw new ArgumentException($"Qwen4 tool call '{call.Name}': arguments must be a JSON object, not {text}.", nameof(call));
    }

    /// <summary>Python's <c>str.strip()</c>: whitespace per <c>str.isspace</c>, which includes U+001C to U+001F (.NET does not).</summary>
    private static string PyStrip(string text)
    {
        static bool IsSpace(char c) => char.IsWhiteSpace(c) || (c >= '' && c <= '');
        int start = 0, end = text.Length;
        while (start < end && IsSpace(text[start])) start++;
        while (end > start && IsSpace(text[end - 1])) end--;
        return text[start..end];
    }

    private static void Sp(List<Segment> segs, string text)
    {
        if (text.Length > 0) segs.Add(new Segment(text, AllowSpecial: true));
    }

    private static void Dt(List<Segment> segs, string text)
    {
        if (text.Length > 0) segs.Add(new Segment(text, AllowSpecial: false));
    }

    private static void Raw(List<Segment> segs, int[] ids) => segs.Add(new Segment("", AllowSpecial: false, RawIds: ids));

    private static int[] TokenizeSegment(Segment s, ILlmTokenizer tokenizer)
    {
        if (s.RawIds is not null) return s.RawIds;
        if (!s.AllowSpecial) return tokenizer.EncodeOrdinary(s.Text);
        // Scaffolding: a control token is its id; the text between control tokens is ordinary.
        List<int> ids = [];
        int i = 0;
        while (i < s.Text.Length)
        {
            (string Token, int Id)? hit = null;
            foreach ((string token, int id) in Specials)
            {
                if (string.CompareOrdinal(s.Text, i, token, 0, token.Length) == 0) { hit = (token, id); break; }
            }
            if (hit is { } h)
            {
                ids.Add(h.Id);
                i += h.Token.Length;
                continue;
            }
            int next = i + 1;
            while (next < s.Text.Length && !StartsWithSpecial(s.Text, next)) next++;
            ids.AddRange(tokenizer.EncodeOrdinary(s.Text[i..next]));
            i = next;
        }
        return [.. ids];
    }

    private static bool StartsWithSpecial(string text, int at)
    {
        foreach ((string token, _) in Specials)
            if (string.CompareOrdinal(text, at, token, 0, token.Length) == 0) return true;
        return false;
    }
}
