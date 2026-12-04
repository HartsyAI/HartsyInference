using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>One assistant chunk of a Duo conversation: the Intent's decision for global chunk <see cref="Index"/>, and what the decoders published
/// after its block. Both decoders run one block late, so <see cref="Video"/> and <see cref="Audio"/> hold block <c>Index - 1</c> (nothing for chunk
/// 0), and <see cref="DuoConversationSession.End"/> publishes the last block.</summary>
public sealed record DuoConversationChunk
{
    /// <summary>The chunk on the conversation clock, counted from 0 at its start; the block the Realization generated for it.</summary>
    public required int Index { get; init; }

    /// <summary>True when the Intent decided <c>&lt;speak&gt;</c>; false for <c>&lt;wait&gt;</c> (the assistant listens).</summary>
    public required bool Speak { get; init; }

    /// <summary>The committed Intent text: <c>&lt;wait&gt;</c>, or <c>&lt;speak&gt;</c> and the words.</summary>
    public required string Text { get; init; }

    /// <summary>What the user said in this chunk, as the Intent read it; empty past the turn.</summary>
    public required string UserText { get; init; }

    /// <summary>How the decision was made (<c>intent_greedy</c>, <c>forced_wait_forward</c>, <c>invalid_action_wait_forward</c>).</summary>
    public required string DecisionSource { get; init; }

    /// <summary>True for the first chunk of a turn that cut the assistant's reply short.</summary>
    public required bool Interrupted { get; init; }

    /// <summary>True when this chunk ended the reply; the session then waits for the next turn.</summary>
    public required bool ReplyComplete { get; init; }

    /// <summary>The video blocks the decoder published after this chunk, RGB8.</summary>
    public required IReadOnlyList<DuoDecodedBlock> Video { get; init; }

    /// <summary>The previous block's audio, <c>[channel][sample]</c> 32 kHz stereo as decoded (see <see
    /// cref="DuoConversationSession.Soundtrack"/>), or
    /// empty when the decoder published none.</summary>
    public required float[] Audio { get; init; }

    public required DuoChunkTimings Timings { get; init; }
}
