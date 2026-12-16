using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Tests.Shared;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The patch embedding every Wan-family transformer starts with. The reference is the host loop it replaced, followed by the same
/// matrix product on the same backend, so the tokens must agree bit for bit.</summary>
public sealed class WanPatchifyTests(ITestOutputHelper output)
{
    private const int Dim = 24;

    /// <summary>Latent <c>(channels, frames, height, width)</c> and patch: Wan 2.x, image to video, a patch over two frames, a single picture,
    /// and a pixel-space model's 16-pixel patch. No two axes are equal, so a swapped pair of axes shows.</summary>
    public static TheoryData<int, int, int, int, int, int, int> Shapes => new()
    {
        { 16, 3, 6, 10, 1, 2, 2 },
        { 36, 5, 4, 14, 1, 2, 2 },
        { 4, 6, 6, 10, 2, 2, 2 },
        { 16, 1, 8, 12, 1, 2, 2 },
        { 3, 2, 32, 48, 1, 16, 16 },
        { 3, 4, 12, 10, 2, 4, 5 },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Cpu_GivesTheHostLoopsBits(int channels, int frames, int height, int width, int pt, int ph, int pw)
    {
        using CpuBackend backend = new();
        AssertSameBits(backend, channels, frames, height, width, (pt, ph, pw));
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_GivesTheHostLoopsBits()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        foreach (object[] shape in Shapes)
        {
            int[] sizes = [.. shape.Cast<int>()];
            AssertSameBits(backend, sizes[0], sizes[1], sizes[2], sizes[3], (sizes[4], sizes[5], sizes[6]));
        }
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Vulkan_GivesTheHostLoopsBits()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        foreach (object[] shape in Shapes)
        {
            int[] sizes = [.. shape.Cast<int>()];
            AssertSameBits(backend, sizes[0], sizes[1], sizes[2], sizes[3], (sizes[4], sizes[5], sizes[6]));
        }
    }

    [Theory]
    [InlineData(3, 6, 9)]
    [InlineData(3, 7, 10)]
    [InlineData(3, 6, 10)]
    public void ALatentThatIsNotAWholeNumberOfPatchesIsRefused(int frames, int height, int width)
    {
        using CpuBackend backend = new();
        using Tensor latent = Random(1, 1, 16, frames, height, width), weight = Random(2, Dim, 16 * 2 * 2 * 2);
        Assert.Throws<ArgumentException>(() => WanDitOps.Patchify(backend, latent, 16, Dim, (2, 2, 2), weight, null));
    }

    /// <summary>The sizes a user is likely to ask for that used to reach the transformer with an odd latent, and failed in the first sampler step.</summary>
    [Theory]
    [InlineData(1920, 1080, 8, 1920, 1088)]
    [InlineData(832, 488, 8, 832, 480)]
    [InlineData(854, 480, 8, 848, 480)]
    [InlineData(1280, 720, 16, 1280, 704)]
    public void TheRecipesRoundASizeToWholePatches(int width, int height, int vaeStride, int expectedWidth, int expectedHeight)
    {
        WanVideoConfig config = new() { VaeSpatialCompression = vaeStride };
        int multiple = VideoRecipeUtils.PatchAlignedMultiple(config.VaeSpatialCompression, config.PatchSize);
        (int roundedWidth, int roundedHeight) = (VideoRecipeUtils.SnapToMultiple(width, multiple), VideoRecipeUtils.SnapToMultiple(height, multiple));

        Assert.Equal((expectedWidth, expectedHeight), (roundedWidth, roundedHeight));
        WanVideoPipeline.RequireWholePatches(roundedWidth, roundedHeight, config, "Wan-Video");
        Assert.Contains($"{width}x{height}", Assert.Throws<ArgumentException>(
            () => WanVideoPipeline.RequireWholePatches(width, height, config, "Wan-Video")).Message);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_DoesNotReadADeviceLatentBack()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor host = Random(1, 1, 16, 3, 6, 10), weight = Random(2, Dim, 64), bias = Random(3, Dim);
        using Tensor latent = new(host.Shape, DType.F32);
        backend.CopyInto(latent, host);
        backend.ResetD2hSyncCount();
        using Tensor tokens = WanDitOps.Patchify(backend, latent, 16, Dim, (1, 2, 2), weight, bias);
        Assert.Equal(0, backend.GetD2hSyncCount());
    }

    /// <summary>Prints the time of the host loop and of the device copy for 480p Wan latents and a 480p pixel-space clip, each on the device and on the
    /// host. The Wan pipelines' UniPC sampler steps on the host, so their latent starts there; a device sampler leaves it on the device.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuBenchmark")]
    public void Cuda_TimeAgainstTheHostLoop()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Report(backend, 16, 9, 60, 104, 2, 1536);
        Report(backend, 16, 21, 60, 104, 2, 1536);
        Report(backend, 36, 21, 60, 104, 2, 5120);
        Report(backend, 3, 21, 480, 832, 16, 1536);
    }

    /// <summary><see cref="Cuda_TimeAgainstTheHostLoop"/> on Vulkan.</summary>
    [VulkanDeviceFact]
    [Trait("Category", "GpuBenchmark")]
    public void Vulkan_TimeAgainstTheHostLoop()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        Report(backend, 16, 9, 60, 104, 2, 1536);
        Report(backend, 16, 21, 60, 104, 2, 1536);
        Report(backend, 36, 21, 60, 104, 2, 5120);
        Report(backend, 3, 21, 480, 832, 16, 1536);
    }

    private void Report(IBackend backend, int channels, int frames, int height, int width, int patch, int dim)
    {
        Report(backend, channels, frames, height, width, patch, dim, onDevice: true);
        Report(backend, channels, frames, height, width, patch, dim, onDevice: false);
    }

    private void Report(IBackend backend, int channels, int frames, int height, int width, int patch, int dim, bool onDevice)
    {
        const int Runs = 9;
        using Tensor host = Random(1, 1, channels, frames, height, width), weight = Random(2, dim, channels * patch * patch), bias = Random(3, dim);
        backend.PreloadWeights([weight, bias]);
        double[] before = new double[Runs], after = new double[Runs];
        // The first pair is warm-up. Each run gets its own device latent: the host loop's read would leave the next run a host copy.
        for (int run = -1; run < Runs; run++)
        {
            double loop = Time(latent => HostLoop(backend, latent, channels, dim, (1, patch, patch), weight, bias));
            double device = Time(latent => WanDitOps.Patchify(backend, latent, channels, dim, (1, patch, patch), weight, bias));
            if (run < 0) continue;
            before[run] = loop;
            after[run] = device;
        }
        Array.Sort(before);
        Array.Sort(after);
        output.WriteLine($"{channels}x{frames}x{height}x{width}, patch {patch}, width {dim}, latent on the {(onDevice ? "device" : "host")}: host loop {before[Runs / 2]:F1} ms ({before[0]:F1} to {before[^1]:F1}), "
            + $"device {after[Runs / 2]:F1} ms ({after[0]:F1} to {after[^1]:F1})");

        double Time(Func<Tensor, Tensor> patchify)
        {
            using Tensor latent = new(host.Shape, DType.F32);
            if (onDevice) backend.CopyInto(latent, host);
            else host.AsReadOnlySpan<float>().CopyTo(latent.AsSpan<float>());
            backend.Sync();
            long start = Stopwatch.GetTimestamp();
            using Tensor tokens = patchify(latent);
            backend.Sync();
            return Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
    }

    private static void AssertSameBits(IBackend backend, int channels, int frames, int height, int width, (int T, int H, int W) patch)
    {
        using Tensor latent = Random(1, 1, channels, frames, height, width);
        using Tensor weight = Random(2, Dim, channels * patch.T * patch.H * patch.W), bias = Random(3, Dim);
        using Tensor expected = HostLoop(backend, latent, channels, Dim, patch, weight, bias);
        using Tensor actual = WanDitOps.Patchify(backend, latent, channels, Dim, patch, weight, bias);
        Assert.Equal(expected.Shape, actual.Shape);
        Assert.True(expected.AsReadOnlySpan<byte>().SequenceEqual(actual.AsReadOnlySpan<byte>()), "the tokens differ from the host loop's");
    }

    // Patch vectors gathered one value at a time in the Conv3d weight's order, then the projection.
    private static Tensor HostLoop(IBackend backend, Tensor latent, int channels, int dim, (int T, int H, int W) patch, Tensor weight, Tensor bias)
    {
        int frames = (int)latent.Shape[2], height = (int)latent.Shape[3], width = (int)latent.Shape[4];
        int gridT = frames / patch.T, gridH = height / patch.H, gridW = width / patch.W;
        using Tensor patches = new(new TensorShape(gridT * gridH * gridW, channels * patch.T * patch.H * patch.W), DType.F32);
        ReadOnlySpan<float> source = latent.AsReadOnlySpan<float>();
        Span<float> target = patches.AsSpan<float>();
        int next = 0;
        for (int t = 0; t < gridT; t++)
            for (int h = 0; h < gridH; h++)
                for (int w = 0; w < gridW; w++)
                    for (int c = 0; c < channels; c++)
                        for (int kt = 0; kt < patch.T; kt++)
                            for (int kh = 0; kh < patch.H; kh++)
                                for (int kw = 0; kw < patch.W; kw++)
                                    target[next++] = source[((c * frames + t * patch.T + kt) * height + h * patch.H + kh) * width + w * patch.W + kw];
        Tensor tokens = new(new TensorShape(gridT * gridH * gridW, dim), DType.F32);
        backend.Linear(tokens, patches, weight, bias);
        return tokens;
    }

    private static Tensor Random(int seed, params long[] dims)
    {
        Tensor tensor = new(new TensorShape(dims), DType.F32);
        Random random = new(seed);
        foreach (ref float value in tensor.AsSpan<float>()) value = random.NextSingle() * 2 - 1;
        return tensor;
    }
}
