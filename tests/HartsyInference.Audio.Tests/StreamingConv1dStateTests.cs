using HartsyInference.Audio.Layers;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed unsafe class StreamingConv1dStateTests
{
    [Fact]
    public void HistoryCarriesAcrossChunksShorterThanTheReceptiveField()
    {
        using StreamingConv1dState state = new(1, 0);
        using Tensor first = Make([1, 10], 2, 1);
        using Tensor paddedFirst = state.Prepend(0, first, 3);
        Assert.Equal(new float[] { 0, 0, 0, 1, 0, 0, 0, 10 }, Read(paddedFirst));
        using Tensor second = Make([2, 3, 20, 30], 2, 2);
        using Tensor paddedSecond = state.Prepend(0, second, 3);
        Assert.Equal(new float[] { 0, 0, 1, 2, 3, 0, 0, 10, 20, 30 }, Read(paddedSecond));
    }

    [Fact]
    public void OverlapCarriesAcrossChunksShorterThanTheOverlap()
    {
        using StreamingConv1dState state = new(0, 1);
        Tensor first = Make([1, 2, 3, 4], 1, 4);
        using Tensor firstOutput = state.SplitTranspose(0, first, 1, 3);
        Assert.Equal(new float[] { 1 }, Read(firstOutput));
        Tensor second = Make([10, 20, 30, 40], 1, 4);
        using Tensor secondOutput = state.SplitTranspose(0, second, 1, 3);
        Assert.Equal(new float[] { 12 }, Read(secondOutput));
        Tensor third = Make([100, 200, 300, 400], 1, 4);
        using Tensor thirdOutput = state.SplitTranspose(0, third, 1, 3);
        Assert.Equal(new float[] { 123 }, Read(thirdOutput));
    }

    [Fact]
    public void ZeroOverlapReturnsTheRawOutputAcrossFrames()
    {
        using StreamingConv1dState state = new(0, 1);
        using Tensor first = state.SplitTranspose(0, Make([1, 2], 1, 2), 2, 0);
        using Tensor second = state.SplitTranspose(0, Make([3, 4], 1, 2), 2, 0);
        Assert.Equal(new float[] { 1, 2 }, Read(first));
        Assert.Equal(new float[] { 3, 4 }, Read(second));
    }

    [Fact]
    public void ReusingASlotWithAnotherShapeIsRejected()
    {
        using StreamingConv1dState state = new(1, 1);
        using Tensor first = Make([1, 2], 2, 1);
        using Tensor history = state.Prepend(0, first, 2);
        using Tensor changed = Make([1], 1, 1);
        Assert.Throws<InvalidOperationException>(() => state.Prepend(0, changed, 2));
        using Tensor badRaw = Make([1, 2], 1, 2);
        Assert.Throws<ArgumentException>(() => state.SplitTranspose(0, badRaw, 1, 2));
    }

    private static Tensor Make(float[] values, int channels, int length)
    {
        Tensor tensor = new(new TensorShape(1, channels, length), DType.F32);
        values.AsSpan().CopyTo(new Span<float>((void*)tensor.DataPointer, values.Length));
        return tensor;
    }

    private static float[] Read(Tensor tensor) => new ReadOnlySpan<float>((void*)tensor.DataPointer, (int)tensor.ElementCount).ToArray();
}
