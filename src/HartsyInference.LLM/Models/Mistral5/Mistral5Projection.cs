using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.BlockScale;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>A CPU projection loaded according to its actual checkpoint scale companion.</summary>
internal sealed class Mistral5Projection(Tensor weight) : IDisposable
{
    /// <summary>Loads an unquantized or MXFP8 projection and owns its storage.</summary>
    internal static Mistral5Projection Load(Mistral5Checkpoint checkpoint, string prefix, int rows, int columns)
    {
        string weightKey = prefix + ".weight";
        Tensor source = checkpoint.GetTensor(weightKey);
        bool mapped = false;
        try
        {
            TensorShape shape = new(rows, columns);
            if (source.Shape != shape || (source.DType != DType.F32 && source.DType != DType.BF16))
                throw new InvalidDataException($"Invalid Mistral 5 projection '{prefix}' shape or dtype.");
            mapped = checkpoint.MapsProjection(weightKey, shape, source.DType);
            return mapped ? new(source) : LoadResident(checkpoint, prefix, source, rows, columns);
        }
        finally
        {
            if (!mapped)
                source.Dispose();
        }
    }

    private static Mistral5Projection LoadResident(Mistral5Checkpoint checkpoint, string prefix, Tensor source, int rows, int columns)
    {
        string scaleKey = prefix + ".qscale_weight";
        if (!checkpoint.Contains(scaleKey))
            return new(source.CastTo(DType.F32));

        if (!checkpoint.Config.UsesFp8Projections || columns % 32 != 0)
            throw new InvalidDataException($"Unexpected Mistral 5 FP8 projection companion '{scaleKey}'.");
        using Tensor scales = checkpoint.GetTensor(scaleKey);
        using Tensor exponents = new(new TensorShape(rows, columns / 32), DType.U8);
        using Tensor packed = new(source.Shape, DType.F8E4M3);
        Fp8BlockE8M0Codec.QuantizeBf16Rows(packed, exponents, source, scales);
        return new(Fp8BlockLinearReference.DequantizeF32(packed, scales, blockRows: 1, blockCols: 32));
    }

    /// <summary>Projects F32 inputs through resident F32 or mapped weights.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor input)
    {
        if (weight.DType == DType.BF16)
            ProjectionOps.ProjectHostHead(backend, output, input, weight, Mistral5Checkpoint.ProjectionWindowRows);
        else
            backend.Linear(output, input, weight, null);
    }

    /// <inheritdoc/>
    public void Dispose() => weight.Dispose();
}
