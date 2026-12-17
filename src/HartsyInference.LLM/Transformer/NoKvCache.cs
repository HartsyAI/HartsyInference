using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>A cache that keeps no keys or values, for one read that is never continued: a bidirectional trunk's single prefill (a
/// classifier or an encoder), whose attention needs each layer's K/V only inside that layer. Each layer attends over its own keys and
/// values (<see cref="RetainsKv"/> is false), so a read of n tokens holds no K/V rows beyond the layer in flight, which for an 8B trunk
/// at 16,384 tokens is the 4.5 GB a <see cref="KvCache"/> would hold. It counts the tokens the trunk advanced it by, so the
/// trunk's own length checks hold; nothing can be read back from it.</summary>
public sealed class NoKvCache : IKvCache, IDisposable
{
    private int _currentLength;

    /// <summary>Creates a cache for a trunk of <paramref name="numLayers"/> layers.</summary>
    public NoKvCache(int numLayers)
    {
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers), numLayers, "numLayers must be > 0");
        NumLayers = numLayers;
    }

    /// <inheritdoc/>
    public int NumLayers { get; }

    /// <inheritdoc/>
    public int CurrentLength => _currentLength;

    /// <summary>False: the layer attends over its own operands and appends nothing.</summary>
    public bool RetainsKv => false;

    /// <summary>Nothing is stored: the layer does not append to a source that retains nothing, so a call here is a caller's mistake.</summary>
    public void AppendStep(IBackend backend, int layer, Tensor newK, Tensor newV) =>
        throw new NotSupportedException($"{nameof(NoKvCache)} keeps no keys or values; a layer must attend over its own operands.");

    /// <summary>There are no keys to read back.</summary>
    public Tensor KeyPrefix(int layer) =>
        throw new InvalidOperationException($"{nameof(NoKvCache)} keeps no keys; layer {layer} K is not stored.");

    /// <summary>There are no values to read back.</summary>
    public Tensor ValuePrefix(int layer) =>
        throw new InvalidOperationException($"{nameof(NoKvCache)} keeps no values; layer {layer} V is not stored.");

    /// <inheritdoc/>
    public void AdvanceLength(int by)
    {
        if (by < 0) throw new ArgumentOutOfRangeException(nameof(by), by, "by must be >= 0");
        _currentLength += by;
    }

    /// <summary>Back to zero tokens.</summary>
    public void Reset() => _currentLength = 0;

    /// <summary>Nothing to free.</summary>
    public void Dispose()
    {
    }
}
