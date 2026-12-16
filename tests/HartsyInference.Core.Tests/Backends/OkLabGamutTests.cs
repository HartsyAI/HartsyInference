using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Backends;

/// <summary><see cref="IBackend.ClipOkLabGamut"/>: the host reference against the published conversion pixel by pixel, what it refuses, and the
/// CUDA and Vulkan kernels against the reference, with no host copy in between.</summary>
public sealed class OkLabGamutTests(ITestOutputHelper output)
{
    /// <summary>How far a device may be from the exact result, as a multiple of the host reference's own rounding error on the same pixels.
    /// The cube root makes colours near black sensitive to the last bit, so an absolute limit would depend on the sample.</summary>
    private const double DeviceErrorRatio = 2;

    private static readonly OkLabNormalization Normalization = new([0.55f, 0.002f, 0.015f], [0.21f, 0.03f, 0.045f]);

    [Fact]
    public void ReferenceMovesEveryPixelIntoTheGamut()
    {
        using CpuBackend backend = new();
        using Tensor input = Pixels([1L, 3, 2, 5, 7], seed: 1);
        using Tensor clipped = new(input.Shape, DType.F32);
        int pixels = (int)(input.ElementCount / 3), moved = 0;

        ((IBackend)backend).ClipOkLabGamut(clipped, input, Normalization);

        float[] from = input.AsReadOnlySpan<float>().ToArray(), to = clipped.AsReadOnlySpan<float>().ToArray();
        for (int i = 0; i < pixels; i++)
        {
            (float r, float g, float b) = Linear(from, i, pixels);
            (float outR, float outG, float outB) = Linear(to, i, pixels);
            Assert.Equal(Math.Clamp(r, 0f, 1f), outR, 4);
            Assert.Equal(Math.Clamp(g, 0f, 1f), outG, 4);
            Assert.Equal(Math.Clamp(b, 0f, 1f), outB, 4);
            if (r is < 0f or > 1f || g is < 0f or > 1f || b is < 0f or > 1f) moved++;
        }
        Assert.InRange(moved, 1, pixels - 1);   // the sample holds colours on both sides of the gamut
    }

    /// <summary>The host reference against the same formulas in double precision, at the size the device tests use.</summary>
    [Fact]
    public void ReferenceIsWithinRoundingOfTheExactResult()
    {
        using Tensor input = Pixels([1L, 3, 4, 33, 65], seed: 3);
        using Tensor clipped = new(input.Shape, DType.F32);
        Core.Backends.Host.OkLabGamutReference.Apply(clipped, input, Normalization);
        double worst = Worst(Exact(input.AsReadOnlySpan<float>().ToArray()), clipped);
        output.WriteLine($"host reference {worst:E2} from the exact result");
        Assert.InRange(worst, 0, 1e-4);   // in standard deviations; one 8-bit level is about 0.02
    }

    [Fact]
    public void BadOperandsAreRefused()
    {
        using CpuBackend cpu = new();
        IBackend backend = cpu;
        using Tensor input = Pixels([3L, 4], seed: 2);
        using Tensor same = new(input.Shape, DType.F32);
        using Tensor reshaped = new(new TensorShape(4, 3), DType.F32);
        using Tensor half = new(input.Shape, DType.F16);

        Assert.Throws<ArgumentException>(() => backend.ClipOkLabGamut(reshaped, input, Normalization));
        Assert.Throws<ArgumentException>(() => backend.ClipOkLabGamut(same, reshaped, Normalization));
        Assert.Throws<NotSupportedException>(() => backend.ClipOkLabGamut(half, input, Normalization));
        Assert.Throws<ArgumentException>(() => backend.ClipOkLabGamut(input, input, Normalization));
        Assert.Throws<ArgumentException>(() => backend.ClipOkLabGamut(same, input, default));
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_MatchesTheReferenceWithoutReadingTheDeviceBack()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor input = Pixels([1L, 3, 4, 33, 65], seed: 3);
        using Tensor onDevice = new(input.Shape, DType.F32);
        using Tensor clipped = new(input.Shape, DType.F32);
        backend.Scale(onDevice, input, 1f);
        long readsBefore = backend.GetD2hSyncCount();

        backend.ClipOkLabGamut(clipped, onDevice, Normalization);

        Assert.Equal(readsBefore, backend.GetD2hSyncCount());
        AssertMatchesReference("CUDA", input, clipped);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Vulkan_MatchesTheReference()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        using Tensor input = Pixels([1L, 3, 4, 33, 65], seed: 3);
        using Tensor clipped = new(input.Shape, DType.F32);

        backend.ClipOkLabGamut(clipped, input, Normalization);

        AssertMatchesReference("Vulkan", input, clipped);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuBenchmark")]
    public void Cuda_TimeAgainstTheReference()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Time("CUDA", backend, backend.Sync);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuBenchmark")]
    public void Vulkan_TimeAgainstTheReference()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        Time("Vulkan", backend, backend.Sync);
    }

    // A 21-frame 832x480 clip, the size one step of a 480p pixel-space model clips.
    private void Time(string name, IBackend backend, Action sync)
    {
        const int runs = 10;
        using Tensor input = Pixels([1L, 3, 21, 480, 832], seed: 4);
        using Tensor host = new(input.Shape, DType.F32);
        Stopwatch hostClock = Stopwatch.StartNew();
        Core.Backends.Host.OkLabGamutReference.Apply(host, input, Normalization);
        hostClock.Stop();
        using Tensor onDevice = new(input.Shape, DType.F32);
        backend.Scale(onDevice, input, 1f);
        using (Tensor warm = new(input.Shape, DType.F32)) backend.ClipOkLabGamut(warm, onDevice, Normalization);
        sync();
        Stopwatch clock = Stopwatch.StartNew();
        for (int i = 0; i < runs; i++)
        {
            using Tensor clipped = new(input.Shape, DType.F32);
            backend.ClipOkLabGamut(clipped, onDevice, Normalization);
        }
        sync();
        output.WriteLine($"{name} gamut clip 21x480x832: {clock.Elapsed.TotalMilliseconds / runs:F2} ms a call, host loop {hostClock.Elapsed.TotalMilliseconds:F0} ms without its copies");
    }

    private void AssertMatchesReference(string name, Tensor input, Tensor actual)
    {
        using Tensor host = new(input.Shape, DType.F32);
        Core.Backends.Host.OkLabGamutReference.Apply(host, input, Normalization);
        double[] exact = Exact(input.AsReadOnlySpan<float>().ToArray());
        double hostError = Worst(exact, host), deviceError = Worst(exact, actual);
        output.WriteLine($"{name}: {deviceError:E2} from the exact result, the host reference {hostError:E2}");
        Assert.True(deviceError <= DeviceErrorRatio * hostError,
            $"{name} is {deviceError:E2} from the exact result; the host reference is {hostError:E2} from it");
    }

    private static double Worst(double[] exact, Tensor actual)
    {
        ReadOnlySpan<float> got = actual.AsReadOnlySpan<float>();
        double worst = 0;
        for (int i = 0; i < exact.Length; i++) worst = Math.Max(worst, Math.Abs(exact[i] - got[i]));
        return worst;
    }

    // The published conversion (Ottosson, 2020) in double precision, written out apart from the code under test.
    private static double[] Exact(float[] x)
    {
        int pixels = x.Length / 3;
        double[] result = new double[x.Length];
        for (int i = 0; i < pixels; i++)
        {
            double L = x[i] * (double)Normalization.StdL + Normalization.MeanL;
            double a = x[pixels + i] * (double)Normalization.StdA + Normalization.MeanA;
            double b = x[2 * pixels + i] * (double)Normalization.StdB + Normalization.MeanB;
            double l = Math.Pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
            double m = Math.Pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
            double s = Math.Pow(L - 0.0894841775 * a - 1.2914855480 * b, 3);
            double red = Math.Clamp(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, 0, 1);
            double green = Math.Clamp(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, 0, 1);
            double blue = Math.Clamp(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s, 0, 1);
            l = Math.Cbrt(0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue);
            m = Math.Cbrt(0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue);
            s = Math.Cbrt(0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue);
            result[i] = (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s - Normalization.MeanL) / Normalization.StdL;
            result[pixels + i] = (1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s - Normalization.MeanA) / Normalization.StdA;
            result[2 * pixels + i] = (0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s - Normalization.MeanB) / Normalization.StdB;
        }
        return result;
    }

    private static (float R, float G, float B) Linear(float[] normalized, int pixel, int pixels) => OkLab.ToLinearSrgb(
        normalized[pixel] * Normalization.StdL + Normalization.MeanL,
        normalized[pixels + pixel] * Normalization.StdA + Normalization.MeanA,
        normalized[2 * pixels + pixel] * Normalization.StdB + Normalization.MeanB);

    // Values well past the gamut on both sides, black and white among them.
    private static Tensor Pixels(long[] shape, int seed)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Random random = new(seed);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 6 - 3);
        return tensor;
    }
}
