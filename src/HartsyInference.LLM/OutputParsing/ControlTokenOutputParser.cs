using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>Streaming parser for a reply framed by single control tokens (<see cref="ControlTokenMarkers"/>): reasoning between the reasoning markers, answer text otherwise, and each
/// tool call as one JSON object <c>{"name":…,"arguments":…}</c> between the tool markers. The markers are token ids, so one can never leak into text or be split across chunks; a
/// stop token ends the turn. Text outside the markers goes through <see cref="IncrementalDetokenizer"/>, so streamed deltas equal a one-shot decode.</summary>
public sealed partial class ControlTokenOutputParser : IOutputParser
{
    // The arguments are API JSON, not HTML: non-ASCII text and quotes stay readable.
    private static readonly JsonSerializerOptions CompactJson = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private readonly IncrementalDetokenizer _detok;
    private readonly int _reasoningOpen, _reasoningClose;
    private readonly int? _toolOpen, _toolClose;
    private readonly HashSet<int> _stops;
    private readonly ToolCallBodyReader _readToolCall;
    private readonly Func<string, string?> _readOpenCallName;
    private readonly string _toolOpenLiteral;
    private readonly StringBuilder _reasoning = new();
    private readonly StringBuilder _content = new();
    private readonly StringBuilder _toolBody = new();
    private readonly List<ChatToolCall> _calls = [];
    private OutputParserSection _section;
    private bool _malformed;
    private bool _completed;
    private bool _truncated;

    /// <summary>Creates a parser that starts in <paramref name="state"/> (reasoning when the prompt ended with the reasoning marker, content otherwise).</summary>
    /// <param name="readToolCall">Reads a tool-call body in a format other than the default JSON object (Qwen4's <c>&lt;function=…&gt;</c> markup); null reads JSON.</param>
    /// <exception cref="InvalidOperationException">The tokenizer lacks one of the markers as a control token.</exception>
    public ControlTokenOutputParser(ILlmTokenizer tokenizer, ControlTokenMarkers markers, OutputParserState state, ToolCallBodyReader? readToolCall = null)
        : this(tokenizer, markers, state, readToolCall, readOpenCallName: null)
    {
    }

    /// <summary>Creates a parser as above whose <paramref name="readOpenCallName"/> names a call the reply ended inside (for the truncation
    /// warning).</summary>
    /// <param name="readOpenCallName">Reads the function name from the start of a call body that never closed, or null when the header did
    /// not get that
    /// far; null reads the JSON body's <c>"name"</c>.</param>
    /// <exception cref="InvalidOperationException">The tokenizer lacks one of the markers as a control token.</exception>
    public ControlTokenOutputParser(ILlmTokenizer tokenizer, ControlTokenMarkers markers, OutputParserState state, ToolCallBodyReader? readToolCall,
        Func<string, string?>? readOpenCallName)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(markers);
        _readToolCall = readToolCall ?? ReadJsonBody;
        _readOpenCallName = readOpenCallName ?? ReadJsonName;
        if ((markers.ToolCallOpen is null) != (markers.ToolCallClose is null))
            throw new ArgumentException("A tool call format needs both its opening and closing markers.", nameof(markers));
        _toolOpenLiteral = markers.ToolCallOpen ?? "";
        _detok = new IncrementalDetokenizer(tokenizer, includeSpecial: false);
        _reasoningOpen = Id(tokenizer, markers.ReasoningOpen);
        _reasoningClose = Id(tokenizer, markers.ReasoningClose);
        _toolOpen = markers.ToolCallOpen is { } open ? Id(tokenizer, open) : null;
        _toolClose = markers.ToolCallClose is { } close ? Id(tokenizer, close) : null;
        _stops = [.. markers.Stops.Select(stop => Id(tokenizer, stop))];
        _section = state.Section == OutputParserSection.Reasoning ? OutputParserSection.Reasoning : OutputParserSection.Content;
    }

    private static int Id(ILlmTokenizer tokenizer, string literal) =>
        tokenizer.SpecialId(literal) ?? throw new InvalidOperationException($"The tokenizer has no '{literal}' control token; it is not the vocabulary this reply format belongs to.");

    /// <summary>True when <paramref name="tokenizer"/> carries every control token <paramref name="markers"/> names.</summary>
    public static bool Handles(ControlTokenMarkers? markers, ILlmTokenizer tokenizer) =>
        markers is not null && tokenizer.SpecialId(markers.ReasoningOpen) is not null && tokenizer.SpecialId(markers.ReasoningClose) is not null
            && markers.Stops.All(stop => tokenizer.SpecialId(stop) is not null)
            && ((markers.ToolCallOpen, markers.ToolCallClose) switch
            {
                (null, null) => true,
                (string open, string close) => tokenizer.SpecialId(open) is not null && tokenizer.SpecialId(close) is not null,
                _ => false,
            });

    /// <inheritdoc />
    public ParsedAssistant Result =>
        new(_reasoning.ToString(), _content.ToString(), [.. _calls], _malformed, _completed) { ToolCallTruncated = _truncated };

    /// <inheritdoc />
    public void Push(int tokenId, Action<ParsedEvent> sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (_section == OutputParserSection.Done) return;
        if (_stops.Contains(tokenId))
        {
            Finish(sink);
            return;
        }
        if (tokenId == _reasoningOpen) { Switch(OutputParserSection.Reasoning, sink); return; }
        if (tokenId == _reasoningClose) { Switch(OutputParserSection.Content, sink); return; }
        if (tokenId == _toolOpen) { Switch(OutputParserSection.ToolCalls, sink); return; }
        if (tokenId == _toolClose)
        {
            if (_section == OutputParserSection.ToolCalls) EndCall(sink);
            else Malformed("a tool-call close marker with no open one", sink);
            return;
        }
        Emit(_detok.Push(tokenId), sink);
    }

    /// <summary>Ends the reply. A tool call still open (the token limit, a stop token or a cancel cut it) is not a call: its text from the
    /// open marker on
    /// becomes the end of the content and a <see cref="ParsedEventKind.ToolCallTruncated"/> event follows it, so the client sees what the model wrote
    /// instead of an empty reply, as llama.cpp's server returns it.</summary>
    public void Finish(Action<ParsedEvent> sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (_section == OutputParserSection.Done) return;
        Emit(_detok.Flush(), sink);
        if (_section == OutputParserSection.ToolCalls) EndTruncatedCall(sink);
        _section = OutputParserSection.Done;
        _completed = true;
        sink(new ParsedEvent(ParsedEventKind.Stop));
    }

    private void Switch(OutputParserSection next, Action<ParsedEvent> sink)
    {
        Emit(_detok.Flush(), sink);
        if (_section == OutputParserSection.ToolCalls)
        {
            Malformed("a tool call interrupted by another marker", sink);
            _toolBody.Clear();
        }
        _section = next;
    }

    private void Emit(string text, Action<ParsedEvent> sink)
    {
        if (text.Length == 0) return;
        switch (_section)
        {
            case OutputParserSection.Reasoning:
                _reasoning.Append(text);
                sink(new ParsedEvent(ParsedEventKind.ReasoningDelta, text));
                break;
            case OutputParserSection.ToolCalls:
                _toolBody.Append(text);
                break;
            default:
                _content.Append(text);
                sink(new ParsedEvent(ParsedEventKind.ContentDelta, text));
                break;
        }
    }

    /// <summary>Closes the open tool call: its body is read by the format's reader; a body it refuses is reported as malformed and dropped.</summary>
    private void EndCall(Action<ParsedEvent> sink)
    {
        Emit(_detok.Flush(), sink);
        string body = _toolBody.ToString();
        _toolBody.Clear();
        _section = OutputParserSection.Content;
        if (!_readToolCall(body, out string name, out string arguments, out string error))
        {
            Malformed(error, sink);
            return;
        }
        int index = _calls.Count;
        sink(new ParsedEvent(ParsedEventKind.ToolCallBegin, name, index));
        sink(new ParsedEvent(ParsedEventKind.ToolCallArgsDelta, arguments, index));
        sink(new ParsedEvent(ParsedEventKind.ToolCallEnd, null, index));
        _calls.Add(new ChatToolCall($"call_{index}", name, arguments));
    }

    /// <summary>Returns the open call as text: the open marker and the body so far go out as content, never as a partial call.</summary>
    private void EndTruncatedCall(Action<ParsedEvent> sink)
    {
        string body = _toolBody.ToString();
        _toolBody.Clear();
        _section = OutputParserSection.Content;
        string text = _toolOpenLiteral + body;
        _content.Append(text);
        // The call's index marks this delta as a cut call's text, which stop strings do not search (StopSequenceGate).
        sink(new ParsedEvent(ParsedEventKind.ContentDelta, text, _calls.Count));
        _truncated = true;
        sink(new ParsedEvent(ParsedEventKind.ToolCallTruncated, _readOpenCallName(body), _calls.Count));
    }

    /// <summary>The <c>"name"</c> of a JSON call body cut short, once its closing quote was written; null before that.</summary>
    private static string? ReadJsonName(string body)
    {
        Match match = JsonNameRegex().Match(body);
        if (!match.Success) return null;
        try
        {
            using JsonDocument quoted = JsonDocument.Parse("\"" + match.Groups["name"].Value + "\"");
            return quoted.RootElement.GetString() is { Length: > 0 } name ? name : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    [GeneratedRegex(@"\A\s*\{\s*""name""\s*:\s*""(?<name>(?:[^""\\]|\\.)*)""", RegexOptions.CultureInvariant)]
    private static partial Regex JsonNameRegex();

    /// <summary>The default body: a JSON object with a string <c>name</c>; its <c>arguments</c> are an object (kept as its compact JSON) or a string (kept as it is).</summary>
    private static bool ReadJsonBody(string body, out string name, out string arguments, out string error)
    {
        name = arguments = error = "";
        try
        {
            using JsonDocument document = JsonDocument.Parse(body);
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("name", out JsonElement nameElement) || nameElement.ValueKind != JsonValueKind.String
                || nameElement.GetString() is not { Length: > 0 } toolName)
            {
                error = "a tool call whose body is not an object with a name";
                return false;
            }
            name = toolName;
            arguments = !root.TryGetProperty("arguments", out JsonElement args) || args.ValueKind == JsonValueKind.Null ? "{}"
                : args.ValueKind == JsonValueKind.String ? args.GetString()! : JsonSerializer.Serialize(args, CompactJson);
            return true;
        }
        catch (JsonException)
        {
            error = "a tool call whose body is not valid JSON";
            return false;
        }
    }

    private void Malformed(string reason, Action<ParsedEvent> sink)
    {
        _malformed = true;
        sink(new ParsedEvent(ParsedEventKind.Malformed, reason));
    }
}
