using HartsyInference.Audio.Layers;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class ResidualChannelNormTests
{
    [Fact]
    public void NormalizesEachFrameAcrossChannelsWithoutChangingInputs()
    {
        using Tensor input = new(new TensorShape(1, 2, 2), DType.F32);
        using Tensor residual = new(input.Shape, DType.F32);
        using Tensor gamma = new(new TensorShape(2), DType.F32);
        using Tensor beta = new(new TensorShape(2), DType.F32);
        float[] original = [1f, 3f, 5f, 7f];
        original.CopyTo(input.AsSpan<float>());
        new float[] { 1f, 1f, -1f, -1f }.CopyTo(residual.AsSpan<float>());
        new float[] { 2f, 3f }.CopyTo(gamma.AsSpan<float>());
        new float[] { 0.5f, -0.5f }.CopyTo(beta.AsSpan<float>());

        using Tensor output = ResidualChannelNorm.Apply(input, residual, gamma, beta, 2, 2, epsilon: 0);

        Assert.Equal(new float[] { -1.5f, -1.5f, 2.5f, 2.5f }, output.AsSpan<float>().ToArray());
        Assert.Equal(original, input.AsSpan<float>().ToArray());
    }

    [Fact]
    public void NormalizesThreeChannelsWithEpsilon()
    {
        using Tensor input = new(new TensorShape(1, 3, 1), DType.F32);
        using Tensor residual = new(input.Shape, DType.F32);
        using Tensor gamma = new(new TensorShape(3), DType.F32);
        using Tensor beta = new(new TensorShape(3), DType.F32);
        new float[] { 0f, 1f, 2f }.CopyTo(input.AsSpan<float>());
        gamma.AsSpan<float>().Fill(1f);

        using Tensor output = ResidualChannelNorm.Apply(input, residual, gamma, beta, 3, 1, epsilon: 1);

        float scale = (float)(1.0 / Math.Sqrt(5.0 / 3.0));
        Assert.Equal(-scale, output.AsSpan<float>()[0], 6);
        Assert.Equal(0f, output.AsSpan<float>()[1]);
        Assert.Equal(scale, output.AsSpan<float>()[2], 6);
    }
}
