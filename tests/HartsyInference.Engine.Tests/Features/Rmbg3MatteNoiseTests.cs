using HartsyInference.Core.Backends;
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

    [Fact]
    public void ADeviceThatReportsItsLaunchLimits_GetsItsOwnLayout()
    {
        TorchCudaNoise.Geometry layout = Rmbg3Matte.LayoutFor(new GpuLaunchLimits(28, 1536), out bool own);
        Assert.True(own);
        Assert.Equal(new TorchCudaNoise.Geometry(28, 1536), layout);
        using Tensor matte = Rmbg3Matte.Noise(Latent, 0, new GpuLaunchLimits(28, 1536));
        using Tensor own3060 = TorchCudaNoise.Randn(Latent, 0, new TorchCudaNoise.Geometry(28, 1536));
        using Tensor fixedLayout = Rmbg3Matte.Noise(Latent, 0);
        Assert.Equal(own3060.AsReadOnlySpan<float>().ToArray(), matte.AsReadOnlySpan<float>().ToArray());
        Assert.NotEqual(fixedLayout.AsReadOnlySpan<float>().ToArray(), matte.AsReadOnlySpan<float>().ToArray());
    }

    [Theory]
    [InlineData(null, null)]
    [InlineData(0, 1536)]
    [InlineData(28, 0)]
    public void ADeviceWithoutUsableLaunchLimits_FallsBackToTheFixedLayout(int? sms, int? threads)
    {
        GpuLaunchLimits? limits = sms is null ? null : new GpuLaunchLimits(sms.Value, threads!.Value);
        Assert.Equal(Rmbg3Matte.UpstreamGpu, Rmbg3Matte.LayoutFor(limits, out bool own));
        Assert.False(own);
    }

    [Fact]
    public void ACudaContext_ReportsItsMultiprocessorsAndThreadsPerMultiprocessor()
    {
        if (!HartsyInference.Cuda.CudaContext.IsAvailable() || HartsyInference.Cuda.CudaContext.GetDeviceCount() == 0)
            return; // No CUDA device in this lane: nothing to read.
        using HartsyInference.Cuda.CudaContext context = new(0);
        Assert.InRange(context.MultiprocessorCount, 1, 1024);
        Assert.InRange(context.MaxThreadsPerMultiprocessor, 256, 4096);
    }
}
