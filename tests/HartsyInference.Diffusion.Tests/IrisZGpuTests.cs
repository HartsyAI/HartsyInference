using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Iris-Z tasks that read an image, on CUDA against the CPU, over the tiny random transformer and VAE. The encoded image's tokens are
/// made on the device; the activation sweep after the VAE phase drops them unless they were read back, and the model then reads zeros. A CPU run
/// cannot show that.</summary>
[Collection(GlobalKnobStore.Name)]
[Trait("Category", "GpuIntegration")]
public sealed class IrisZGpuTests(ITestOutputHelper output)
{
    private const int Size = 32;

    [CudaDeviceFact]
    public void ImageToDepth_ReadsThePhoto()
    {
        Compare((fixture, blank) =>
        {
            using Tensor photo = IrisZTestData.Random(new Random(9), 1, 3, Size, Size);
            if (blank) photo.AsSpan<float>().Clear();
            return Array.ConvertAll(fixture.Pipeline.ImageToDepth(photo, 4, 2, [20]), static v => (double)v);
        });
    }

    [CudaDeviceFact]
    public void DepthToImage_ReadsTheDepthMap()
    {
        Compare((fixture, blank) =>
        {
            float[] depth = new float[Size * Size];
            for (int i = 0; i < depth.Length && !blank; i++) depth[i] = -1f + 2f * (i % Size) / (Size - 1);
            TextToImageRequest request = new() { Prompt = "", Width = Size, Height = Size, Steps = 2, CfgScale = 4f, Seed = 4 };
            return Array.ConvertAll(fixture.Pipeline.DepthToImage(depth, null, null, request).Rgb, static v => (double)v);
        });
    }

    /// <summary>CUDA must land far closer to the CPU than a blank input does, and a blank input must matter at all.</summary>
    private void Compare(Func<IrisZPipelineFixture, bool, double[]> run)
    {
        using IDisposable knobs = KnobProfile.Create("iris-z-gpu").With(EngineKnobs.DitF16, false).Push();
        double[] expected, blank, actual;
        using (IrisZPipelineFixture cpu = new(skyCeiling: 1f))
        {
            expected = run(cpu, false);
            blank = run(cpu, true);
        }
        using (CudaBackend cuda = GpuDevices.OpenCuda())
        using (IrisZPipelineFixture device = new(skyCeiling: 1f, cuda))
            actual = run(device, false);
        double distance = MeanDifference(actual, expected), effect = MeanDifference(blank, expected);
        output.WriteLine($"CUDA is {distance:E3} from the CPU; blanking the input moves the CPU's result by {effect:E3}");
        Assert.True(effect > 0);
        Assert.True(distance < 0.1 * effect, $"CUDA is {distance:E3} from the CPU, and losing the input is worth {effect:E3}");
    }

    private static double MeanDifference(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, static (x, y) => Math.Abs(x - y)).Average();
    }
}
