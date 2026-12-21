using HartsyInference.Audio.Layers;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class ChannelNormTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NormalizesEachFrameAndAppliesOptionalGelu(bool geluAfter)
    {
        using Tensor input = new(new TensorShape(1, 2, 2), DType.F32);
        using Tensor gamma = new(new TensorShape(2), DType.F32);
        using Tensor beta = new(new TensorShape(2), DType.F32);
        new float[] { 1f, 3f, 5f, 7f }.CopyTo(input.AsSpan<float>());
        gamma.AsSpan<float>().Fill(1f);

        ChannelNorm.ApplyInPlace(input, gamma, beta, 2, 2, geluAfter);

        float low = geluAfter ? -0.1586554f : -1f;
        float high = geluAfter ? 0.8413447f : 1f;
        Assert.All(input.AsSpan<float>().ToArray()[..2], value => Assert.InRange(value, low - 0.00001f, low + 0.00001f));
        Assert.All(input.AsSpan<float>().ToArray()[2..], value => Assert.InRange(value, high - 0.00001f, high + 0.00001f));
    }
}
