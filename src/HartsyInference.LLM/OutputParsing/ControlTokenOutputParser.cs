using System.Text;
using System.Text.Json;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>Streaming parser for a reply framed by single control tokens (<see cref="ControlTokenMarkers"/>): reasoning between the reasoning markers, answer text otherwise, and each
/// tool call as one JSON object <c>{"name":…,"arguments":…}</c> between the tool markers. The markers are token ids, so one can never leak into text or be split across chunks; a
/// stop token ends the turn. Text outside the markers goes through <see cref="IncrementalDetokenizer"/>, so streamed deltas equal a one-shot decode.</summary>
public sealed class ControlTokenOutputParser : IOutputParser
{
    // The arguments are API JSON, not HTML: non-ASCII text and quotes stay readable.
    private static readonly JsonSerializerOptions CompactJson = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private readonly IncrementalDetokenizer _detok;
    private readonly int _reasoningOpen, _reasoningClose, _toolOpen, _toolClose;
    private readonly HashSet<int> _stops;
    private readonly ToolCallBodyReader _readToolCall;
    private readonly StringBuilder _reasoning = new();
    private readonly StringBuilder _content = new();
    private readonly StringBuilder _toolBody = new();
    private readonly List<ChatToolCall> _calls = [];
    private OutputParserSection _section;
    private bool _malformed;
    private bool _completed;

    /// <summary>Creates a parser that starts in <paramref name="state"/> (reasoning when the prompt ended with the reasoning marker, content otherwise).</summary>
    /// <param name="readToolCall">Reads a tool-call body in a format other than the default JSON object (Qwen4's <c>&lt;function=…&gt;</c> markup); null reads JSON.</param>
    /// <exception cref="InvalidOperationException">The tokenizer lacks one of the markers as a control token.</exception>
    public ControlTokenOutputParser(ILlmTokenizer tokenizer, ControlTokenMarkers markers, OutputParserState state, ToolCallBodyReader? readToolCall = null)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(markers);
        _readToolCall = readToolCall ?? ReadJsonBody;
        _detok = new IncrementalDetokenizer(tokenizer, includeSpecial: false);
        _reasoningOpen = Id(tokenizer, markers.ReasoningOpen);
        _reasoningClose = Id(tokenizer, markers.ReasoningClose);
        _toolOpen = Id(tokenizer, markers.ToolCallOpen);
        _toolClose = Id(tokenizer, markers.ToolCallClose);
        _stops = [.. markers.Stops.Select(stop => Id(tokenizer, stop))];
        _section = state.Section == OutputParserSection.Reasoning ? OutputParserSection.Reasoning : OutputParserSection.Content;
    }

    private static int Id(ILlmTokenizer tokenizer, string literal) =>
        tokenizer.SpecialId(literal) ?? throw new InvalidOperationException($"The tokenizer has no '{literal}' control token; it is not the vocabulary this reply format belongs to.");

    /// <summary>True when <paramref name="tokenizer"/> carries every control token <paramref name="markers"/> names.</summary>
    public static bool Handles(ControlTokenMarkers? markers, ILlmTokenizer tokenizer) =>
        markers is not null && new[] { markers.ReasoningOpen, markers.ReasoningClose, markers.ToolCallOpen, markers.ToolCallClose }.Concat(markers.Stops)
            .All(literal => tokenizer.SpecialId(literal) is not null);

    /// <inheritdoc />
    public ParsedAssistant Result => new(_reasoning.ToString(), _content.ToString(), [.. _calls], _malformed, _completed);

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

    /// <inheritdoc />
    public void Finish(Action<ParsedEvent> sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (_section == OutputParserSection.Done) return;
        Emit(_detok.Flush(), sink);
        if (_section == OutputParserSection.ToolCalls) Malformed("a tool call that never closed", sink);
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
