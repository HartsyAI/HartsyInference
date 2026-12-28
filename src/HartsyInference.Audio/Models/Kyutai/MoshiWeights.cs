using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Kyutai;

/// <summary>Own only the conversions and split projections made for a Moshi component.
/// A failure partway through the tensor table leaves every completed copy reachable for disposal.</summary>
internal sealed class MoshiWeights : IDisposable
{
    private readonly List<IDisposable> _copies = [];

    internal Tensor Take(Tensor weight) => TensorCasts.EnsureF32(weight, _copies);

    // Slice the original representation first. An F32 source still needs a separate copy
    // so each projection has its own identity in the backend's weight cache.
    internal Tensor Rows(Tensor source, int first, int count, int width)
    {
        if (source.Shape.Rank != 2 || source.Shape[1] != width)
            throw new InvalidDataException($"Expected a Moshi projection with {width} columns, got {source.Shape}.");
        using Tensor view = source.SliceRows(first, count);
        return Copy(view);
    }

    internal Tensor Flatten(Tensor source, int width)
    {
        using Tensor view = source.Reshape(new TensorShape(width));
        return Copy(view);
    }

    private Tensor Copy(Tensor view)
    {
        Tensor copy = view.CastTo(DType.F32);
        _copies.Add(copy);
        return copy;
    }

    public void Dispose()
    {
        CompositeDisposable copies = new([.. _copies]);
        _copies.Clear();
        copies.Dispose();
    }
}
