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
}
