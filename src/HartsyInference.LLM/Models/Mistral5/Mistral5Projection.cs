using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.BlockScale;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>A CPU projection loaded according to its actual checkpoint scale companion.</summary>
internal sealed class Mistral5Projection : IDisposable
{
    private readonly Tensor _weight;
    private readonly Tensor? _scale;

    private Mistral5Projection(Tensor weight, Tensor? scale)
    {
        _weight = weight;
        _scale = scale;
    }

    /// <summary>Loads an unquantized or MXFP8 projection and owns its storage.</summary>
    internal static Mistral5Projection Load(Mistral5Checkpoint checkpoint, string prefix, int rows, int columns)
    {
        using Tensor source = checkpoint.GetTensor(prefix + ".weight");
        TensorShape shape = new(rows, columns);
        if (source.Shape != shape || (source.DType != DType.F32 && source.DType != DType.BF16))
            throw new InvalidDataException($"Invalid Mistral 5 projection '{prefix}' shape or dtype.");
        string scaleKey = prefix + ".qscale_weight";
        if (!checkpoint.Contains(scaleKey))
            return new(source.CastTo(DType.F32), null);

        if (!checkpoint.Config.UsesFp8Projections || columns % 32 != 0)
            throw new InvalidDataException($"Unexpected Mistral 5 FP8 projection companion '{scaleKey}'.");
        using Tensor scales = checkpoint.GetTensor(scaleKey);
        using Tensor exponents = new(new TensorShape(rows, columns / 32), DType.U8);
        Tensor packed = new(shape, DType.F8E4M3);
        try
        {
            Fp8BlockE8M0Codec.QuantizeBf16Rows(packed, exponents, source, scales);
            return new(packed, scales.To(DeviceKind.Cpu));
        }
        catch
        {
            packed.Dispose();
            throw;
        }
    }

    /// <summary>Projects F32 inputs, decoding stored FP8 weights with their supplied block scales when present.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor input)
    {
        if (_scale is null)
            backend.Linear(output, input, _weight, null);
        else
            backend.Fp8BlockLinear(output, input, _weight, _scale, null, blockRows: 1, blockCols: 32);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _scale?.Dispose();
        _weight.Dispose();
    }
}
