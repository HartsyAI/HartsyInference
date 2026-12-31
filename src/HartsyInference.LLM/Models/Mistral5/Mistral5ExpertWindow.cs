using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer.Quant;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>One decoder's reusable packed expert. Reading the selected file ranges avoids faulting
/// a growing share of the expert bank into the process working set during a long generation.</summary>
internal sealed class Mistral5ExpertWindow : IDisposable
{
    private readonly List<Tensor> _owned = new(4);
    private readonly PackedMxfp4Expert _expert;
    private bool _disposed;

    internal Mistral5ExpertWindow(Mistral5Config config)
    {
        int hidden = config.ExpertIntermediateSize, latent = config.ExpertLatentSize;
        try
        {
            _expert = new(null, Allocate(hidden, latent), Allocate(latent, hidden));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Both matrices store two values per byte and one E8M0 scale per 32 values.</summary>
    internal static long RequiredBytes(Mistral5Config config)
    {
        long elements = (long)config.ExpertIntermediateSize * config.ExpertLatentSize;
        return checked(2 * (elements / 2 + elements / 32));
    }

    /// <summary>The returned expert is borrowed until the next read. The caller retains the source views.</summary>
    internal PackedMxfp4Expert Read(PackedMxfp4Expert source)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (source.Gate is not null)
            throw new ArgumentException("Mistral 5 routed experts are ungated.", nameof(source));
        Copy(source.Up.Packed, _expert.Up.Packed);
        Copy(source.Up.Recipe.Scale!, _expert.Up.Recipe.Scale!);
        Copy(source.Down.Packed, _expert.Down.Packed);
        Copy(source.Down.Recipe.Scale!, _expert.Down.Recipe.Scale!);
        return _expert;
    }

    private static unsafe void Copy(Tensor source, Tensor destination)
    {
        if (source.DType != DType.U8 || source.Shape != destination.Shape)
            throw new InvalidDataException("Mistral 5 packed expert does not fit the decoder window.");
        MappedTensorReads.Read(source, 0, (byte*)destination.DataPointer, destination.ElementCount);
    }

    private PackedMxfp4Projection Allocate(int rows, int columns)
    {
        Tensor packed = new(new TensorShape(rows, columns / 2), DType.U8);
        _owned.Add(packed);
        Tensor scales = new(new TensorShape(rows, columns / 32), DType.U8);
        _owned.Add(scales);
        return PackedMxfp4Projection.Create(packed, scales, rows, columns, "routed expert");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor tensor in _owned)
            tensor.Dispose();
    }
}
