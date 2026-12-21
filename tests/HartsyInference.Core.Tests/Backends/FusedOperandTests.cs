using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class FusedOperandTests
{
    [Fact]
    public void ChunkActivationKeepsRowsAndGatesSeparate()
    {
        using Tensor input = new(new TensorShape(2, 4), DType.F32);
        using Tensor scale = new(new TensorShape(2, 2), DType.F32);
        using Tensor gate = new(new TensorShape(2, 2), DType.F32);
        float[] values = [2, 3, 0, -1, 4, 5, 1, 2];
        values.CopyTo(input.AsSpan<float>());
        ChunkActivateReference.Apply([scale, gate], input, [ChunkActivation.OnePlus, ChunkActivation.Sigmoid]);
        Assert.Equal(new float[] { 3, 4, 5, 6 }, scale.AsSpan<float>().ToArray());
        Assert.Equal(0.5f, gate.AsSpan<float>()[0]);
        Assert.Equal(0.26894142f, gate.AsSpan<float>()[1], 6);
        Assert.Equal(0.73105858f, gate.AsSpan<float>()[2], 6);
        Assert.Equal(0.88079708f, gate.AsSpan<float>()[3], 6);
    }

    [Fact]
    public void DepthwiseUsesZeroPaddingAtBothEdgesOfEachFrame()
    {
        using Tensor input = new(new TensorShape(2, 1, 2, 2), DType.F32);
        using Tensor output = new(new TensorShape(2, 1, 2, 1), DType.F32);
        using Tensor taps = new(new TensorShape(3, 3, 2), DType.F32);
        float[] values = [1, 0, 2, 1, 3, 0, 4, -1];
        values.CopyTo(input.AsSpan<float>());
        taps.AsSpan<float>().Fill(1);
        DepthwiseConvGluReference.Run(output, input, taps, null, 2, 1, 2, 3, false);
        for (int i = 0; i < 4; i++)
            Assert.Equal(i < 2 ? 2.1931757f : -1.8825899f, output.AsSpan<float>()[i], 5);
    }

    [Fact]
    public void ChunkOutputsCannotOverwriteEachOther()
    {
        using Tensor input = new(new TensorShape(2, 4), DType.F32);
        using Tensor output = new(new TensorShape(2, 2), DType.F32);
        Assert.Throws<ArgumentException>(() => ChunkActivateReference.Validate([output, output], input,
            [ChunkActivation.Identity, ChunkActivation.OnePlus]));
    }

    [Theory]
    [InlineData(0, 4)]
    [InlineData(2, 0)]
    [InlineData(2, 4294967297L)]
    public void InvalidChunkDimensionsFailBeforeAnyTransfers(long rows, long width)
    {
        using Tensor input = new(new TensorShape(rows, width), DType.F32);
        using Tensor output = new(new TensorShape(rows, (int)width), DType.F32);
        Assert.ThrowsAny<ArgumentException>(() => ChunkActivateReference.Validate([output], input, [ChunkActivation.Identity]));
    }

    [Fact]
    public void CudaChunkLimitAppliesToOneRowAndFixedArgumentSlots()
    {
        Assert.Equal(8L * int.MaxValue, CudaKernels.ValidateChunkLaunch(1, 1, 8, int.MaxValue));
        Assert.Equal(32, CudaKernels.ValidateChunkLaunch(8, 8, 2, 2));
        Assert.Throws<ArgumentException>(() => CudaKernels.ValidateChunkLaunch(9, 9, 1, 1));
        Assert.Throws<ArgumentException>(() => CudaKernels.ValidateChunkLaunch(2, 1, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaKernels.ValidateChunkLaunch(2, 2, 1, 1 << 30));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaKernels.ValidateChunkLaunch(1, 1, long.MaxValue, 1));
    }

    [Fact]
    public void VectorDepthwiseNeedsAllFourAlignedPointers()
    {
        Assert.True(CudaKernels.DepthwisePointersAligned(16, 32, 48, 0));
        Assert.True(CudaKernels.DepthwisePointersAligned(16, 32, 48, 64));
        Assert.False(CudaKernels.DepthwisePointersAligned(18, 32, 48, 64));
        Assert.False(CudaKernels.DepthwisePointersAligned(16, 34, 48, 64));
        Assert.False(CudaKernels.DepthwisePointersAligned(16, 32, 52, 64));
        Assert.False(CudaKernels.DepthwisePointersAligned(16, 32, 48, 68));
    }

    [Fact]
    public void DepthwiseRejectsChannelsThatWrapTheHostStride()
    {
        const long channels = 1L << 31;
        using Tensor input = new(new TensorShape(2, channels), DType.BF16);
        using Tensor taps = new(new TensorShape(channels), DType.F32);
        using Tensor output = new(new TensorShape(2, channels / 2), DType.BF16);
        Assert.ThrowsAny<ArgumentException>(() => DepthwiseConvGluReference.Validate(output, input, taps, null, 1, 1, 2, 1));
    }
}
