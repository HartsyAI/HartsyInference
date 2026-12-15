using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Iris-Z on CUDA against the CPU, over the tiny random transformer and VAE, for the inputs that are made on the device before an
/// activation sweep: the encoded image's tokens, and the joint task's two noise grids. The sweep drops them unless they were read back, and the
/// model then reads zeros. A CPU run cannot show that.</summary>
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

    /// <summary>The prompt is encoded after the noise is made, and a prompt-cache miss sweeps.</summary>
    [CudaDeviceFact]
    public void JointImageAndDepth_StartsFromItsNoise()
    {
        Compare((fixture, other) =>
        {
            TextToImageRequest request = new() { Prompt = "", Width = Size, Height = Size, Steps = 2, CfgScale = 1f, Seed = other ? 5 : 4 };
            return Array.ConvertAll(fixture.Pipeline.TextToImage(new IrisZPrompt([7, 8, 9, 10]), null, request, IrisZDepthOutput.Joint).Rgb, static v => (double)v);
        });
    }

    [CudaDeviceFact]
    public void DepthToImage_ReadsTheDepthMap()
    {
        Compare((fixture, blank) =>
        {
            float[] depth = new float[Size * Size];
            for (int i = 0; i < depth.Length && !blank; i++) depth[i] = -1f + 2f * (i % Size) / (Size - 1);
            TextToImageRequest request = new() { Prompt = "", Width = Size, Height = Size, Steps = 2, CfgScale = 1f, Seed = 4 };
            return Array.ConvertAll(fixture.Pipeline.DepthToImage(depth, null, null, request).Rgb, static v => (double)v);
        });
    }

    /// <summary>CUDA must land far closer to the CPU than a run with the input replaced (true) does, and replacing it must matter at all. The
    /// replacement sets a scale; it is not the failure itself, since a blank image does not encode to zero tokens.</summary>
    private void Compare(Func<IrisZPipelineFixture, bool, double[]> run)
    {
        using IDisposable knobs = KnobProfile.Create("iris-z-gpu").With(EngineKnobs.DitF16, false).Push();
        double[] expected, replaced, actual;
        using (IrisZPipelineFixture cpu = new(skyCeiling: 1f))
        {
            expected = run(cpu, false);
            replaced = run(cpu, true);
        }
        using (CudaBackend cuda = GpuDevices.OpenCuda())
        using (IrisZPipelineFixture device = new(skyCeiling: 1f, cuda))
            actual = run(device, false);
        double distance = MeanDifference(actual, expected), effect = MeanDifference(replaced, expected);
        output.WriteLine($"CUDA is {distance:E3} from the CPU; replacing the input moves the CPU's result by {effect:E3}");
        Assert.True(effect > 0);
        Assert.True(distance < 0.1 * effect, $"CUDA is {distance:E3} from the CPU, and losing the input is worth {effect:E3}");
    }

    private static double MeanDifference(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, static (x, y) => Math.Abs(x - y)).Average();
    }
}
