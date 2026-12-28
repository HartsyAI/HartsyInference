using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Segmentation.Sam3;

/// <summary>Resolves and checks named checkpoint tensors. A pipeline binds its groups to one owner
/// so only weights actually requested by a module are widened, once per source tensor.</summary>
internal sealed class Sam3WeightAccess : IDisposable
{
    private readonly Dictionary<Tensor, Tensor> _copies = new(ReferenceEqualityComparer.Instance);
    private bool _disposed;

    private sealed class Group(Sam3WeightAccess owner, IReadOnlyDictionary<string, Tensor> weights)
        : Dictionary<string, Tensor>(weights, StringComparer.Ordinal)
    {
        internal Sam3WeightAccess Owner { get; } = owner;
    }

    internal IReadOnlyDictionary<string, Tensor> Bind(IReadOnlyDictionary<string, Tensor> weights)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new Group(this, weights);
    }

    /// <summary>Returns the tensor under <paramref name="key"/> as F32; throws naming the key when it is absent or mis-shaped.</summary>
    /// <param name="weights">Checkpoint tensors keyed relative to their component prefix.</param>
    /// <param name="key">Weight key to resolve.</param>
    /// <param name="expectedShape">Required dimensions in order.</param>
    public static Tensor Require(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] expectedShape)
    {
        Tensor source = CheckpointTensors.Require(weights, "Sam3", key, expectedShape);
        return weights is Group group ? group.Owner.Resolve(source) : TensorCasts.EnsureF32(source);
    }

    private Tensor Resolve(Tensor source)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (source.DType == DType.F32) return source;
        if (_copies.TryGetValue(source, out Tensor? existing)) return existing;
        Tensor copy = TensorCasts.EnsureF32(source);
        try
        {
            _copies.Add(source, copy);
            return copy;
        }
        catch
        {
            copy.Dispose();
            throw;
        }
    }

    /// <summary>Release only private widened copies. The checkpoint loader owns every source.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor copy in _copies.Values) copy.Dispose();
        _copies.Clear();
    }
}
