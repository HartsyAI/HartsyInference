using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.BlockScale;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>A resident F32 CPU projection preserving the checkpoint's block-scaled values.</summary>
internal sealed class Mistral5Projection(Tensor weight) : IDisposable
{
    /// <summary>Loads an unquantized or MXFP8 projection and widens it once to the admitted F32 size.</summary>
    internal static Mistral5Projection Load(Mistral5Checkpoint checkpoint, string prefix, int rows, int columns)
    {
        using Tensor source = checkpoint.GetTensor(prefix + ".weight");
        TensorShape shape = new(rows, columns);
        if (source.Shape != shape || (source.DType != DType.F32 && source.DType != DType.BF16))
            throw new InvalidDataException($"Invalid Mistral 5 projection '{prefix}' shape or dtype.");
        string scaleKey = prefix + ".qscale_weight";
        if (!checkpoint.Contains(scaleKey))
            return new(source.CastTo(DType.F32));

        if (!checkpoint.Config.UsesFp8Projections || columns % 32 != 0)
            throw new InvalidDataException($"Unexpected Mistral 5 FP8 projection companion '{scaleKey}'.");
        using Tensor scales = checkpoint.GetTensor(scaleKey);
        using Tensor exponents = new(new TensorShape(rows, columns / 32), DType.U8);
        using Tensor packed = new(shape, DType.F8E4M3);
        Fp8BlockE8M0Codec.QuantizeBf16Rows(packed, exponents, source, scales);
        return new(Fp8BlockLinearReference.DequantizeF32(packed, scales, blockRows: 1, blockCols: 32));
    }

    /// <summary>Projects F32 inputs through the loaded weight.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor input) => backend.Linear(output, input, weight, null);

    /// <inheritdoc/>
    public void Dispose() => weight.Dispose();
}
