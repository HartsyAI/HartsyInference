using HartsyInference.Core.Backends.Cpu;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>PixVid's whole sampling loop against the unchanged upstream code, F32 on the CPU on both sides: guidance 4, the gamut clamp, whole
/// timesteps and the sigma floor, over the sample after every step and the final RGB bytes.</summary>
public sealed class PixVidSamplingParityTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void EverySampleMatchesUpstream(int run)
    {
        using CpuBackend backend = new();

        Dictionary<string, double> errors = PixVidSampling.Compare(backend, PixVidSampling.Runs[run]);

        foreach ((string stage, double error) in errors) output.WriteLine($"{stage}: {error:E2}");
        Assert.InRange(errors["rgb"], 0, 1);
        errors.Remove("rgb");
        Assert.All(errors, entry => Assert.True(entry.Value <= 5e-5, $"{entry.Key}: {entry.Value:E3} exceeds 5E-5"));
    }
}
