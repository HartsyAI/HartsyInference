namespace HartsyInference.LLM.OutputParsing;

/// <summary>The event vocabulary an <see cref="IOutputParser"/> streams to its sink.</summary>
public enum ParsedEventKind
{
    /// <summary>Incremental reasoning text (inside the model's think block).</summary>
    ReasoningDelta,

    /// <summary>Incremental user-visible answer text. A <see cref="ParsedEvent.ToolCallIndex"/> of 0 or more marks the text of a tool call the reply
    /// ended inside (see <see cref="ToolCallTruncated"/>), the model's partial call rather than its answer.</summary>
    ContentDelta,

    /// <summary>A tool call opened; <see cref="ParsedEvent.Text"/> is its bare name.</summary>
    ToolCallBegin,

    /// <summary>A fragment of the open tool call's JSON arguments; fragments concatenate to the final arguments.</summary>
    ToolCallArgsDelta,

    /// <summary>The open tool call is complete.</summary>
    ToolCallEnd,

    /// <summary>The open tool call was dropped because the format broke; its argument fragments must be discarded.</summary>
    ToolCallAbort,

    /// <summary>The completion ended (end-of-sequence seen or the stream finished).</summary>
    Stop,

    /// <summary>The completion violated the format; <see cref="ParsedEvent.Text"/> says how. Parsing continues without throwing.</summary>
    Malformed,

    /// <summary>The completion ended inside a tool call that never closed: its text went out as a content delta just before this event and the call
    /// is not reported. <see cref="ParsedEvent.Text"/> is the function name when the call's header got that far, else null.</summary>
    ToolCallTruncated,
}
