namespace HartsyInference.Engine.Services;

/// <summary>What the user's speech recogniser heard up to the end of one chunk.</summary>
public sealed record DuoUserSpeechChunk
{
    /// <summary>Zero-based index of the chunk just stepped.</summary>
    public required int ChunkIndex { get; init; }

    /// <summary>Start of the chunk, in seconds from the first sample of the session.</summary>
    public required double StartSeconds { get; init; }

    /// <summary>End of the chunk, in seconds from the first sample of the session.</summary>
    public required double EndSeconds { get; init; }

    /// <summary>The text heard so far for this chunk: the words that start in it, joined by spaces. A word near the live
    /// edge can still change on the next step, so read <see cref="NewlyFinal"/> for text that will not.</summary>
    public required string Text { get; init; }

    /// <summary>The words behind <see cref="Text"/>, each with its time and whether it is final.</summary>
    public required IReadOnlyList<DuoUserSpeechWord> Words { get; init; }

    /// <summary>Words committed by this step, each reported exactly once over a session. They belong to this chunk or to an
    /// earlier one (see <see cref="DuoUserSpeechWord.ChunkIndex"/>), because a word is held back until its end is settled.</summary>
    public required IReadOnlyList<DuoUserSpeechWord> NewlyFinal { get; init; }

    /// <summary>True when the recent audio was silent, so no model ran for this step.</summary>
    public required bool DecodeSkipped { get; init; }

    /// <summary>Wall time of this step, in milliseconds, including waiting for the device.</summary>
    public required double ElapsedMilliseconds { get; init; }

    /// <summary>True when the text comes from a stand-in recogniser, not Qwen3-ASR with its forced aligner. No parity with
    /// Duo's own recogniser is claimed for it.</summary>
    public required bool IsStandIn { get; init; }

    /// <summary>Which recogniser produced the text, in the plan's naming (<c>qwen3-asr</c> or <c>whisper-stopgap</c>).</summary>
    public required string Source { get; init; }

    /// <summary>The model that ran, for example <c>whisper:base</c>.</summary>
    public required string Model { get; init; }
}
