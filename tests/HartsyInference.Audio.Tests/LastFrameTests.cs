using HartsyInference.Audio.Layers;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class LastFrameTests
{
    [Fact]
    public void CopiesLastFrameOfEachBatchAndOwnsItsStorage()
    {
        using Tensor input = new(new TensorShape(2, 3, 2), DType.F32);
        new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }.CopyTo(input.AsSpan<float>());
        using Tensor result = LastFrame.Copy(input, 2);
        input.AsSpan<float>().Clear();

        Assert.Equal(new TensorShape(2, 1, 2), result.Shape);
        Assert.Equal(new float[] { 5, 6, 11, 12 }, result.AsSpan<float>().ToArray());
    }
}
