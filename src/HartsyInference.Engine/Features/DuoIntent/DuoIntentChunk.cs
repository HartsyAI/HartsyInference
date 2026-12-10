namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One chunk's Intent decision and rows.</summary>
public sealed record DuoIntentChunk
{
    public required int GlobalIndex { get; init; }

    public required int Local { get; init; }

    /// <summary>The committed body decoded: <c>&lt;wait&gt;</c>, or <c>&lt;speak&gt;</c> and the words.</summary>
    public required string Text { get; init; }

    public required int[] TokenIds { get; init; }

    /// <summary>What greedy decoding produced before the commit rule.</summary>
    public required int[] RawTokenIds { get; init; }

    public required bool Speak { get; init; }

    public required bool ActionValid { get; init; }

    public required bool GateApplied { get; init; }

    public required string DecisionSource { get; init; }

    /// <summary>The cache positions of the committed tokens.</summary>
    public required int[] InputRows { get; init; }

    /// <summary>The chunk's rows after the shared rows: <c>[start, end)</c> in the Realization's text.</summary>
    public required (int Start, int End) IntentStateRows { get; init; }

    public required bool Ended { get; init; }

    public required bool Truncated { get; init; }

    public required bool ReplyComplete { get; init; }

    public required int ReplyWaitChunks { get; init; }

    /// <summary>The user's text for this chunk; empty for a chunk past the input (its video is reused).</summary>
    public required string UserText { get; init; }

    /// <summary>The Intent rows of the committed tokens, <c>[TokenIds.Length, hidden]</c> row-major.</summary>
    public required float[] Rows { get; init; }
}
