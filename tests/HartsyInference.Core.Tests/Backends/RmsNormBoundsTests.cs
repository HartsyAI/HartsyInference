using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class RmsNormBoundsTests
{
    [Theory]
    [InlineData(3, 4)]
    [InlineData(4, 3)]
    public unsafe void ShortWeightOrDestinationIsRejectedBeforeWriting(int weights, int outputs)
    {
        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(1, 4), DType.F32);
        input.AsSpan<float>().Fill(1f);
        // Pad physical storage so a regression stays within the allocation.
        float* scales = stackalloc float[4] { 1, 1, 1, 71 };
        float* result = stackalloc float[4] { 43, 43, 43, 43 };
        using Tensor weight = new(scales, new TensorShape(weights), DType.F32);
        using Tensor output = new(result, new TensorShape(outputs), DType.F32);
        Assert.Throws<ArgumentException>(() => backend.RmsNorm(output, input, weight, 1e-6f));
        for (int i = 0; i < 4; i++) Assert.Equal(43f, result[i]);
    }

    [Fact]
    public void InvalidNormDestinationLeavesResidualAlone()
    {
        using IBackend backend = new CpuBackend();
        using Tensor a = new(new TensorShape(2, 4), DType.F32);
        using Tensor b = new(a.Shape, DType.F32);
        using Tensor resid = new(a.Shape, DType.F32);
        using Tensor norm = new(new TensorShape(9), DType.F32);
        using Tensor weight = new(new TensorShape(4), DType.F32);
        resid.AsSpan<float>().Fill(43f);
        Assert.Throws<ArgumentException>(() => backend.AddRmsNormEmitQ8(resid, norm, a, b, weight, 1e-6f));
        Assert.All(resid.AsReadOnlySpan<float>().ToArray(), x => Assert.Equal(43f, x));
    }

    [Fact]
    public void MissingOrUnrepresentableRowGeometryIsRejectedBeforeAllocation()
    {
        using IBackend backend = new CpuBackend();
        using Tensor weight = new(new TensorShape(1), DType.F32);
        foreach (TensorShape shape in new[] { new TensorShape(ReadOnlySpan<long>.Empty), new TensorShape(1, 0),
            new TensorShape((long)int.MaxValue + 1, 1), new TensorShape(1, (long)int.MaxValue + 1) })
        {
            using Tensor input = new(shape, DType.F32);
            using Tensor output = new(shape, DType.F32);
            Assert.Throws<ArgumentException>(() => backend.RmsNorm(output, input, weight, 1e-6f));
        }
    }

    [Fact]
    public void EachResidualInputAndBothSandwichWeightsMustCoverTheRow()
    {
        using IBackend backend = new CpuBackend();
        using Tensor input = new(new TensorShape(1, 4), DType.F32);
        using Tensor shortOperand = new(new TensorShape(3), DType.F32);
        using Tensor weight = new(new TensorShape(4), DType.F32);
        using Tensor resid = new(input.Shape, DType.F32);
        using Tensor norm = new(input.Shape, DType.F32);
        resid.AsSpan<float>().Fill(43f);
        Assert.Throws<ArgumentException>(() => backend.AddRmsNorm(resid, norm, input, shortOperand, weight, 1e-6f));
        Assert.Throws<ArgumentException>(() => backend.RmsNormAdd(resid, shortOperand, input, weight, 1e-6f));
        Assert.Throws<ArgumentException>(() => backend.NormAddRmsNormEmitQ8(resid, norm, input, input, shortOperand, weight, 1e-6f));
        Assert.Throws<ArgumentException>(() => backend.NormAddRmsNormEmitQ8(resid, norm, input, input, weight, shortOperand, 1e-6f));
        Assert.All(resid.AsReadOnlySpan<float>().ToArray(), x => Assert.Equal(43f, x));
    }

    [Fact]
    public void EqualElementCountAndInPlaceNormalizationStillWork()
    {
        using IBackend backend = new CpuBackend();
        using Tensor input = new(new TensorShape(2, 4), DType.F32);
        using Tensor weight = new(new TensorShape(1, 4), DType.F32);
        using Tensor output = new(new TensorShape(8), DType.F32);
        input.AsSpan<float>().Fill(2f);
        weight.AsSpan<float>().Fill(3f);
        backend.RmsNormEmitQ8(output, input, weight, 1e-6f);
        backend.RmsNorm(input, input, weight, 1e-6f);
        Assert.Equal(output.AsReadOnlySpan<float>().ToArray(), input.AsReadOnlySpan<float>().ToArray());
        Assert.All(output.AsReadOnlySpan<float>().ToArray(), x => Assert.InRange(x, 2.999f, 3.001f));
    }
}
