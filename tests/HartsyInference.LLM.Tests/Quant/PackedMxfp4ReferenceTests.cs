using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using Xunit;

namespace HartsyInference.LLM.Tests.Quant;

public sealed class PackedMxfp4ReferenceTests
{
    [Theory]
    [InlineData(-126, 7, 253, 6f)]
    [InlineData(-126, 15, 253, -6f)]
    [InlineData(-127, 7, 254, 6f)]
    [InlineData(126, 1, 0, 0.25f)]
    [InlineData(0, 7, 127, 6f)]
    public void AFiniteProductSurvivesAnExtremeWeight(int exponent, int code, int scaleByte, float expected)
    {
        using Tensor input = new(new TensorShape(1, 32), DType.F32);
        using Tensor weight = new(new TensorShape(1, 16), DType.U8);
        using Tensor scale = new(new TensorShape(1, 1), DType.U8);
        using Tensor result = new(new TensorShape(1, 1), DType.F32);
        input.AsSpan<float>().Clear();
        weight.AsSpan<byte>().Clear();
        input.AsSpan<float>()[0] = MathF.ScaleB(1, exponent);
        weight.AsSpan<byte>()[0] = (byte)code;
        scale.AsSpan<byte>()[0] = (byte)scaleByte;
        QuantRecipe recipe = new()
        {
            Encoding = QuantEncoding.Mxfp4E8M0, Geometry = new BlockGeometry(1, 32), ScaleDType = DType.U8,
            LogicalRows = 1, LogicalCols = 32, Scale = scale,
        };

        Mxfp4LinearReference.Apply(result, input, weight, recipe);

        Assert.Equal(expected, result.AsReadOnlySpan<float>()[0]);
    }
}
