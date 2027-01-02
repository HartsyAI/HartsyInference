using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>Reads Inkling 2's typed messages. The optional name in a header never becomes visible text.</summary>
public sealed class Inkling2OutputParser : IOutputParser
{
    private static readonly ControlTokenMarkers Markers = new()
    {
        ReasoningOpen = "<|content_thinking|>",
        ReasoningClose = "<|content_text|>",
        ToolCallOpen = "<|content_invoke_tool_json|>",
        ToolCallClose = "<|end_message|>",
        Stops = ["<|content_model_end_sampling|>"],
    };

    private readonly ControlTokenOutputParser _body;
    private readonly bool _includeReasoning;
    private readonly int _message, _text, _thinking, _call, _end, _stop;
    private readonly int? _error, _raw;
    // A template can prefill the first message marker. Its header ends at the first content type either way.
    private bool _header = true;
    private bool _tool;

    /// <summary>Uses control token IDs from the model vocabulary, including its end-of-sampling token.</summary>
    public Inkling2OutputParser(ILlmTokenizer tokenizer, bool includeReasoning = true)
    {
        _includeReasoning = includeReasoning;
        _body = new ControlTokenOutputParser(tokenizer, Markers, OutputParserState.Content, ReadCall);
        _message = tokenizer.SpecialId("<|message_model|>") ?? throw new InvalidOperationException("Missing Inkling 2 model message token.");
        _text = tokenizer.SpecialId(Markers.ReasoningClose)!.Value;
        _thinking = tokenizer.SpecialId(Markers.ReasoningOpen)!.Value;
        _call = tokenizer.SpecialId(Markers.ToolCallOpen!)!.Value;
        _end = tokenizer.SpecialId(Markers.ToolCallClose!)!.Value;
        _stop = tokenizer.SpecialId(Markers.Stops[0])!.Value;
        _error = tokenizer.SpecialId("<|content_tool_error|>");
        _raw = tokenizer.SpecialId("<|content_invoke_tool_text|>");
    }

    /// <inheritdoc/>
    public ParsedAssistant Result => _body.Result;

    /// <inheritdoc/>
    public void Push(int tokenId, Action<ParsedEvent> sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (tokenId == _stop)
        {
            Finish(sink);
            return;
        }
        if (tokenId == _message || tokenId == _end)
        {
            // All message kinds share one terminator. Only a closed JSON invocation is a call.
            _body.Push(tokenId == _end && _tool ? _end : _text, sink);
            _header = true;
            _tool = false;
            return;
        }
        if (tokenId == _error || tokenId == _raw) tokenId = _text;
        if (tokenId == _thinking || tokenId == _text || tokenId == _call)
        {
            // Effort zero can still produce a typed thinking message. Skip its body until the next content type.
            _header = tokenId == _thinking && !_includeReasoning;
            _tool = tokenId == _call;
        }
        if (!_header) _body.Push(tokenId, sink);
    }

    /// <inheritdoc/>
    public void Finish(Action<ParsedEvent> sink) => _body.Finish(sink);

    private static bool ReadCall(string body, out string name, out string arguments, out string error)
    {
        name = arguments = error = "";
        try
        {
            using JsonDocument document = JsonDocument.Parse(body);
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("name", out JsonElement fn)
                || fn.ValueKind != JsonValueKind.String || fn.GetString() is not { Length: > 0 } function
                || !root.TryGetProperty("args", out JsonElement args) || args.ValueKind != JsonValueKind.Object)
            {
                error = "Inkling 2 tool call requires a function name and an args object.";
                return false;
            }
            name = function;
            arguments = args.GetRawText();
            return true;
        }
        catch (JsonException)
        {
            error = "Invalid Inkling 2 tool-call JSON.";
            return false;
        }
    }
}
