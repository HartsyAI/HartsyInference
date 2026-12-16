using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The tensors one loaded BiRefNet runs with: the copies made at load, which it frees, and every weight its layers read, which stay on the
/// device between images. A device backend keeps only large tensors by itself and would upload the several hundred small ones again for each image.</summary>
internal sealed class BiRefNetWeights : IDisposable
{
    private readonly List<Tensor> _owned = [];
    private readonly List<Tensor> _resident = [];

    /// <summary>Every weight the layers read.</summary>
    public IReadOnlyList<Tensor> Resident => _resident;

    /// <summary>A checkpoint tensor in F32: itself, still owned by its loader, or a converted copy.</summary>
    public Tensor Take(Tensor checkpoint)
    {
        if (checkpoint.DType != DType.F32) return Own(checkpoint.CastTo(DType.F32));
        _resident.Add(checkpoint);
        return checkpoint;
    }

    /// <summary>A weight made at load; freed with the model.</summary>
    public Tensor Own(Tensor made)
    {
        _owned.Add(made);
        _resident.Add(made);
        return made;
    }

    public void Dispose()
    {
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
        _resident.Clear();
    }
}
