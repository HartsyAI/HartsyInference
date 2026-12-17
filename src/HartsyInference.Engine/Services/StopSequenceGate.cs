using System.Text;
using HartsyInference.LLM.OutputParsing;

namespace HartsyInference.Engine.Services;

/// <summary>Cuts a reply's content at the first stop string. It sits between the reply parser and the chunk translator: content deltas
/// pass through it, holding back only
/// the tail that could still grow into a stop string, so no part of one is ever emitted. Reasoning and tool-call events pass through
/// untouched, and are never searched; so does the text of a tool call the reply ended inside (a content delta with a call index), which
/// the parser returns as content but which is the model's partial call, not its answer.</summary>
/// <remarks>llama.cpp's server searches the whole decoded text, reasoning and tool-call markup included; here only the answer is
/// searched, since a stop string inside a think
/// block would otherwise end the reply before it began. A stop string spread over several deltas, or over a multi-byte character the
/// parser held back, is found because the
/// match runs on the joined text, not on the deltas. The earliest-starting match wins when several stop strings complete in one delta.</remarks>
internal sealed class StopSequenceGate
{
    private readonly IReadOnlyList<string> _stops;
    private readonly Action<ParsedEvent> _downstream;
    private readonly Action? _onMatch;
    private readonly StringBuilder _text = new();
    private string _held = "";

    /// <param name="stops">The stop strings; empty ones are ignored.</param>
    /// <param name="downstream">Receives every event the gate lets through.</param>
    /// <param name="onMatch">Called once, when a stop string completes, so decoding can end before another token is generated.</param>
    public StopSequenceGate(IEnumerable<string> stops, Action<ParsedEvent> downstream, Action? onMatch = null)
    {
        ArgumentNullException.ThrowIfNull(stops);
        _stops = [.. stops.Where(static s => s.Length > 0)];
        _downstream = downstream;
        _onMatch = onMatch;
    }

    /// <summary>True once a stop string has completed; every later event is dropped.</summary>
    public bool Matched { get; private set; }

    /// <summary>The content passed on so far: the reply's answer, cut at the stop string.</summary>
    public string Text => _text.ToString();

    /// <summary>Handles one parser event.</summary>
    public void Handle(ParsedEvent e)
    {
        if (Matched) return;
        if (e is { Kind: ParsedEventKind.ContentDelta, ToolCallIndex: >= 0 })
        {
            // A cut tool call's text is the model's partial call, not its answer: like a complete call, it is not searched, and it is kept whole.
            Flush();
            _text.Append(e.Text);
            _downstream(e);
            return;
        }
        if (e.Kind != ParsedEventKind.ContentDelta || string.IsNullOrEmpty(e.Text))
        {
            // The content segment ended, so what was held cannot become a stop string: it goes out ahead of this event.
            Flush();
            _downstream(e);
            return;
        }
        string buffer = _held + e.Text;
        int match = -1;
        foreach (string stop in _stops)
        {
            int at = buffer.IndexOf(stop, StringComparison.Ordinal);
            if (at >= 0 && (match < 0 || at < match)) match = at;
        }
        if (match >= 0)
        {
            _held = "";
            Matched = true;
            Emit(buffer[..match]);
            _onMatch?.Invoke();
            return;
        }
        int keep = LongestPartialSuffix(buffer);
        _held = buffer[^keep..];
        Emit(buffer[..^keep]);
    }

    /// <summary>Releases the held tail: generation ended without a stop string completing, so it is ordinary content.</summary>
    public void Flush()
    {
        if (Matched || _held.Length == 0) return;
        string held = _held;
        _held = "";
        Emit(held);
    }

    private void Emit(string text)
    {
        if (text.Length == 0) return;
        _text.Append(text);
        _downstream(new ParsedEvent(ParsedEventKind.ContentDelta, text));
    }

    /// <summary>The length of the longest suffix of <paramref name="buffer"/> that is a proper prefix of some stop string.</summary>
    private int LongestPartialSuffix(string buffer)
    {
        int best = 0;
        foreach (string stop in _stops)
        {
            for (int k = Math.Min(stop.Length - 1, buffer.Length); k > best; k--)
            {
                if (buffer.EndsWith(stop.AsSpan(0, k), StringComparison.Ordinal))
                {
                    best = k;
                    break;
                }
            }
        }
        return best;
    }
}
