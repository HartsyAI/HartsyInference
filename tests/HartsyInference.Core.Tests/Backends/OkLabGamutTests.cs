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
    /// <summary>The largest difference a device may have from the reference, in normalized units. The cube root and the contraction of a
    /// multiply-add differ per backend; dividing by the smallest standard deviation scales both up.</summary>
    private const float DeviceTolerance = 2e-5f;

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
        using Tensor expected = new(input.Shape, DType.F32);
        Core.Backends.Host.OkLabGamutReference.Apply(expected, input, Normalization);
        ReadOnlySpan<float> want = expected.AsReadOnlySpan<float>(), got = actual.AsReadOnlySpan<float>();
        float worst = 0f;
        for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - got[i]));
        output.WriteLine($"{name} worst difference {worst:E2}");
        Assert.True(worst <= DeviceTolerance, $"{name} is {worst:E2} from the reference; the limit is {DeviceTolerance:E2}");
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
