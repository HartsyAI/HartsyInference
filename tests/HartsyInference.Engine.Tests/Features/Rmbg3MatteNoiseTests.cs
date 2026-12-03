using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>The starting noise of an RMBG 3.0 matte: torch's CUDA generator on the upstream card, seed 0 unless asked (CPU, no weights).</summary>
public sealed class Rmbg3MatteNoiseTests
{
    private static readonly TensorShape Latent = new(1, 32, 108, 144);

    [Fact]
    public void Noise_IsTheTorchCudaDrawOfTheUpstreamCard()
    {
        using Tensor matte = Rmbg3Matte.Noise(Latent, 0);
        using Tensor expected = TorchCudaNoise.Randn(Latent, 0, Rmbg3Matte.UpstreamGpu);
        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), matte.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void Noise_IsStandardNormalAndFollowsTheSeed()
    {
        using Tensor a = Rmbg3Matte.Noise(Latent, 0);
        using Tensor b = Rmbg3Matte.Noise(Latent, 1);
        float[] v = a.AsReadOnlySpan<float>().ToArray();
        double mean = v.Average(x => (double)x), std = Math.Sqrt(v.Average(x => ((double)x - mean) * ((double)x - mean)));
        Assert.InRange(mean, -0.01, 0.01);
        Assert.InRange(std, 0.99, 1.01);
        Assert.NotEqual(v, b.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void TheDefaultSeedIsTheCardsZero() => Assert.Equal(0, Rmbg3Matte.Seed);
}
