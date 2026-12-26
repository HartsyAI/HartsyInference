using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Routes only answer deltas to speech and withholds proposed calls until a clean stop.</summary>
internal sealed class FishReplyDecoder
{
    private static readonly string[] Markup =
    [
        "<think", "</think", "<tool_", "</tool_", "<function=", "</function", "<parameter=", "</parameter", "<|"
    ];

    private readonly IOutputParser _parser;
    private readonly StopSequenceGate _speech;
    private readonly Action<ParsedEvent> _sink;
    private readonly IReadOnlyDictionary<string, IReadOnlyDictionary<string, bool>> _offered;
    private readonly int _thinkOpen;
    private readonly int _thinkClose;
    private readonly int _toolOpen;
    private readonly int _toolClose;
    private readonly int _endTurn;
    private readonly int _endText;
    private bool _thinking;
    private bool _calling;
    private bool _malformed;
    private bool _stopped;
    private int _count;

    public FishReplyDecoder(ILlmTokenizer tokenizer, bool thinking, IReadOnlyList<ToolSpec> tools, Action<string>? onText)
    {
        _thinking = thinking;
        _thinkOpen = Require("<think>");
        _thinkClose = Require("</think>");
        _toolOpen = Require("<tool_call>");
        _toolClose = Require("</tool_call>");
        _endTurn = Require("<|im_end|>");
        _endText = Require("<|endoftext|>");
        _offered = ToolSchema.StringParameters(tools);
        if (_offered.Count != tools.Count || _offered.Keys.Any(string.IsNullOrWhiteSpace))
        {
            throw new ArgumentException("Each offered tool needs a distinct function name.", nameof(tools));
        }
        OutputParserState state = thinking ? OutputParserState.Reasoning : OutputParserState.Content;
        _parser = new Qwen4ConversationEncoder().CreateParser(tokenizer, state, tools);
        _speech = new StopSequenceGate(Markup, e => onText?.Invoke(e.Text!));
        _sink = Handle;

        int Require(string marker) => tokenizer.SpecialId(marker)
            ?? throw new InvalidDataException($"Missing Thinker control token {marker}.");
    }

    /// <summary>Returns true at a stop or format violation. Never pass another token after that point.</summary>
    public bool Push(int token)
    {
        _count++;
        if (token == _endTurn || token == _endText)
        {
            _stopped = true;
            _malformed |= _thinking;
        }
        else if (token == _thinkOpen || token == _thinkClose)
        {
            bool opening = token == _thinkOpen;
            _malformed |= _calling || _thinking == opening;
            _thinking = opening;
        }
        else if (token == _toolOpen || token == _toolClose)
        {
            bool opening = token == _toolOpen;
            _malformed |= _thinking || _calling == opening;
            _calling = opening;
        }
        // Only text and the six controls above belong to the reply vocabulary.
        else if ((uint)token >= (uint)_endText)
        {
            _malformed = true;
        }
        if (!_malformed) _parser.Push(token, _sink);
        return _stopped || _malformed || _speech.Matched;
    }

    public FishThinkerReply Finish()
    {
        _parser.Finish(_sink);
        ParsedAssistant parsed = _parser.Result;
        string text = _speech.Text;
        bool unfinishedMarkup = !parsed.ToolCallTruncated && parsed.Content.Length != text.Length;
        bool malformed = _malformed || _speech.Matched || parsed.Malformed || unfinishedMarkup;
        bool limited = !_stopped && !malformed;
        List<ChatToolCall> proposals = [];
        int duplicates = 0;
        if (_stopped && !malformed && !parsed.ToolCallTruncated)
        {
            HashSet<(string, string)> seen = [];
            foreach (ChatToolCall call in parsed.ToolCalls)
            {
                if (!_offered.ContainsKey(call.Name))
                {
                    malformed = true;
                    proposals.Clear();
                    break;
                }
                if (seen.Add((call.Name, call.ArgumentsJson))) proposals.Add(call);
                else duplicates++;
            }
        }
        return new FishThinkerReply(text, proposals, _count, limited, malformed, parsed.ToolCallTruncated, duplicates);
    }

    private void Handle(ParsedEvent e)
    {
        if (e.Kind == ParsedEventKind.Malformed) _malformed = true;
        if (!_malformed && e is { Kind: ParsedEventKind.ContentDelta, ToolCallIndex: < 0 })
        {
            _speech.Handle(e);
        }
    }
}
