using HartsyInference.Core.Backends;

namespace HartsyInference.LLM.Decision;

/// <summary>The trunk of a decision model that scores typed options from hidden states: one pass over a whole record gives every
/// position's final hidden state, and the output embedding table gives the row of any token, which the head reads as that token's
/// meaning. Nothing here is specific to a trunk family, so a Qwen3.5 release (Clef) and a Qwen4 release (Clef-2) run the same head.</summary>
public interface IDecisionBackbone : IDisposable
{
    /// <summary>The width of one hidden row, which is also the width of an output embedding row.</summary>
    int HiddenSize { get; }

    /// <summary>Runs <paramref name="ids"/> from a fresh state and returns every position's final hidden state (after the last norm, before the
    /// output projection), <c>[ids.Count, <see cref="HiddenSize"/>]</c> row-major. The trunk stops at its next pass boundary once
    /// <paramref name="cancel"/> is set and throws <see cref="OperationCanceledException"/>; a trunk that cannot be interrupted checks it before it starts.</summary>
    /// <exception cref="ArgumentException"><paramref name="ids"/> is empty.</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancel"/> was set.</exception>
    float[] ForwardHiddenStates(IBackend backend, IReadOnlyList<int> ids, CancellationToken cancel);

    /// <summary>The output embedding row (<c>lm_head</c>) of <paramref name="token"/> as <see cref="HiddenSize"/> floats.</summary>
    float[] OutputEmbeddingRow(int token);
}
