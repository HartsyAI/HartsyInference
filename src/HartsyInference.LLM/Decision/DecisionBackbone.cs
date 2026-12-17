using HartsyInference.Core.Backends;

namespace HartsyInference.LLM.Decision;

/// <summary>An <see cref="IDecisionBackbone"/> made of two functions over a trunk it owns: the hidden rows of a sequence and the output embedding row of a token.
/// What differs between trunk families is only those two functions, so every family builds its backbone here rather than in a class of its own.</summary>
public sealed class DecisionBackbone : IDecisionBackbone
{
    /// <summary>Writes the output embedding row of <paramref name="token"/> into <paramref name="destination"/> (<c>HiddenSize</c> floats).</summary>
    public delegate void OutputRowWriter(int token, Span<float> destination);

    private readonly Func<IBackend, IReadOnlyList<int>, CancellationToken, float[]> _hiddenRows;
    private readonly OutputRowWriter _outputRow;
    private readonly IDisposable _owner;

    /// <param name="hiddenSize">The width of a hidden row.</param>
    /// <param name="hiddenRows">The hidden rows of a sequence, run from a fresh state.</param>
    /// <param name="outputRow">The output embedding row of a token.</param>
    /// <param name="owner">What <see cref="Dispose"/> releases: the trunk.</param>
    public DecisionBackbone(int hiddenSize, Func<IBackend, IReadOnlyList<int>, CancellationToken, float[]> hiddenRows, OutputRowWriter outputRow, IDisposable owner)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);
        ArgumentNullException.ThrowIfNull(hiddenRows);
        ArgumentNullException.ThrowIfNull(outputRow);
        ArgumentNullException.ThrowIfNull(owner);
        HiddenSize = hiddenSize;
        _hiddenRows = hiddenRows;
        _outputRow = outputRow;
        _owner = owner;
    }

    /// <inheritdoc />
    public int HiddenSize { get; }

    /// <inheritdoc />
    public float[] ForwardHiddenStates(IBackend backend, IReadOnlyList<int> ids, CancellationToken cancel)
    {
        if (ids.Count == 0)
        {
            throw new ArgumentException("At least one token is required.", nameof(ids));
        }
        cancel.ThrowIfCancellationRequested();
        return _hiddenRows(backend, ids, cancel);
    }

    /// <inheritdoc />
    public float[] OutputEmbeddingRow(int token)
    {
        float[] row = new float[HiddenSize];
        _outputRow(token, row);
        return row;
    }

    /// <inheritdoc />
    public void Dispose() => _owner.Dispose();
}
