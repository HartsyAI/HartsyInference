using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Annotators;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The tensors one loaded BiRefNet runs with: the copies made at load, which it frees, and every weight its layers read, which stay on the
/// device between images. A device backend keeps only large tensors by itself and would upload the several hundred small ones again for each image.</summary>
internal sealed class BiRefNetWeights(bool inspect = false) : IDisposable
{
    private readonly List<Tensor> _owned = [];
    private readonly List<Tensor> _resident = [];

    /// <summary>Every weight the layers read.</summary>
    public IReadOnlyList<Tensor> Resident => _resident;

    /// <summary>Private F32 buffers and the load high-water mark, including one fold's temporary casts.</summary>
    internal long OwnedBytes { get; private set; }
    internal long PeakBytes { get; private set; }

    /// <summary>A checkpoint tensor in F32: itself, still owned by its loader, or a converted copy.</summary>
    public Tensor Take(Tensor checkpoint)
    {
        if (checkpoint.DType != DType.F32)
            return Own(inspect ? new Tensor(checkpoint.Shape, DType.F32) : checkpoint.CastTo(DType.F32));
        _resident.Add(checkpoint);
        return checkpoint;
    }

    /// <summary>Record a shape without invoking the value transform during header inspection.</summary>
    internal Tensor Transform(Tensor source, TensorShape shape, Func<Tensor, Tensor> convert, bool widenFirst = false)
    {
        Tensor result = Own(inspect ? new Tensor(shape, DType.F32) : convert(source));
        if (inspect && widenFirst && source.DType != DType.F32)
            PeakBytes = Math.Max(PeakBytes, checked(OwnedBytes + source.ElementCount * sizeof(float)));
        return result;
    }

    /// <summary>Folded outputs are always owned, even from F32. A reshape transfers their storage.
    /// ConvBnFold keeps widened inputs until both outputs have been written.</summary>
    internal (Tensor Weight, Tensor Bias) Fold(IReadOnlyDictionary<string, Tensor> tensors, string conv, string bn,
        float eps, TensorShape? reshaped = null)
    {
        Tensor kernel = tensors[$"{conv}.weight"];
        long channels = kernel.Shape[0];
        if (channels <= 0 || reshaped is { } shape && shape.ElementCount != kernel.ElementCount)
            throw new InvalidDataException($"Invalid BiRefNet convolution shape for {conv}.");
        long temporary = Widening(kernel);
        if (tensors.TryGetValue($"{conv}.bias", out Tensor? bias)) AddVector(bias);
        AddVector(tensors[$"{bn}.weight"]);
        AddVector(tensors[$"{bn}.bias"]);
        AddVector(tensors[$"{bn}.running_mean"]);
        AddVector(tensors[$"{bn}.running_var"]);
        if (inspect)
        {
            Tensor weight = Own(new Tensor(reshaped ?? kernel.Shape, DType.F32));
            Tensor offset = Own(new Tensor(new TensorShape(channels), DType.F32));
            PeakBytes = Math.Max(PeakBytes, checked(OwnedBytes + temporary));
            return (weight, offset);
        }
        (Tensor folded, Tensor foldedBias) = ConvBnFold.Fold(tensors, conv, bn, eps);
        return (Own(reshaped is { } target ? folded.IntoShape(target) : folded), Own(foldedBias));

        void AddVector(Tensor vector)
        {
            if (vector.ElementCount != channels)
                throw new InvalidDataException($"BiRefNet convolution {conv} needs {channels} channels for its bias and BatchNorm.");
            temporary = checked(temporary + Widening(vector));
        }

        static long Widening(Tensor t) => t.DType == DType.F32 ? 0 : checked(t.ElementCount * sizeof(float));
    }

    /// <summary>A weight made at load; freed with the model.</summary>
    private Tensor Own(Tensor made)
    {
        _owned.Add(made);
        _resident.Add(made);
        OwnedBytes = checked(OwnedBytes + made.ElementCount * sizeof(float));
        PeakBytes = Math.Max(PeakBytes, OwnedBytes);
        return made;
    }

    public void Dispose()
    {
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
        _resident.Clear();
    }
}
