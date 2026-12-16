using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A FLUX.3 edit on CUDA against the CPU. The reference's tokens once came back as zeros: their only copy was on the device when the
/// activation sweep after the VAE phase ran. A CPU run cannot show that.</summary>
[Collection(GlobalKnobStore.Name)]
[Trait("Category", "GpuIntegration")]
public sealed class Flux3EditGpuTests
{
    [CudaDeviceFact]
    public void OnCuda_AnEdit_GivesTheCpuImage()
    {
        foreach (bool flowMap in new[] { false, true })
        {
            byte[] expected, unconditioned;
            using (Flux3TinyPipeline cpu = new(flowMap))
            {
                expected = cpu.Generate(reference: true);
                unconditioned = cpu.Generate(reference: true, blankReference: true);
            }
            using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            using Flux3TinyPipeline device = new(flowMap, cuda);
            byte[] actual = device.Generate(reference: true);
            double distance = MeanDifference(actual, expected), effect = MeanDifference(unconditioned, expected);
            Assert.True(effect > 1, $"flow map {flowMap}: the reference moves the CPU's image by only {effect:F3} levels, so this test shows nothing");
            Assert.True(distance < 0.1 * effect, $"flow map {flowMap}: CUDA is {distance:F3} levels from the CPU; the reference is worth {effect:F3}");
        }
    }

    private static double MeanDifference(byte[] a, byte[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, static (x, y) => Math.Abs(x - y)).Average();
    }
}
