using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MiniMax-H3 video VAE encoder pads right and bottom by one reflected row and column before every spatially strided
/// downsample. That pad now runs through <see cref="IBackend.Pad"/>; these tests hold it bit-equal to the host loop it replaced, which
/// is kept here verbatim as the oracle.</summary>
public sealed class MiniMaxH3VideoVaeEncoderPadTests
{
    public static TheoryData<int, int> Sizes => new()
    {
        { 2, 2 }, { 2, 3 }, { 3, 2 }, { 3, 3 }, { 4, 5 }, { 5, 4 }, { 7, 8 }, { 8, 8 }, { 9, 6 }, { 16, 17 },
    };

    [Theory]
    [MemberData(nameof(Sizes))]
    public void TheBackendPadIsBitEqualToTheHostLoopOnCpu(int height, int width)
    {
        using CpuBackend backend = new();
        AssertBitEqual(backend, channels: 3, frames: 2, height, width);
    }

    /// <summary>The host loop read index -1 at an extent of 1 (out of bounds); the backend refuses, as <c>F.pad(mode="reflect")</c> does.</summary>
    [Theory]
    [InlineData(1, 4)]
    [InlineData(4, 1)]
    [InlineData(1, 1)]
    public void AnExtentOfOneIsRefused(int height, int width)
    {
        using CpuBackend backend = new();
        using Tensor x = Fill(1, 2, height, width, seed: 3);
        Assert.Throws<ArgumentException>(() => MiniMaxH3VideoVaeEncoder.PadRightBottomReflect(backend, x).Dispose());
    }

    /// <summary>Dispose releases the convolutions' own copies, leaves the loader's tensors readable, and can run twice.</summary>
    [Fact]
    public void DisposeIsIdempotentAndLeavesTheLoadersTensors()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo", "duo_l3_reference_weights.safetensors"));
        Dictionary<string, Tensor> weights = loader.GetAllTensors();
        MiniMaxH3VideoVaeEncoder encoder = new(new MiniMaxH3VideoVaeConfig
        {
            EncoderChannelMult = [1, 1, 1, 1, 2], EncoderSpaceDown = [2, 2, 2, 2, 1], EncoderTimeDown = [1, 2, 2, 1, 1], EncoderResBlocks = 1,
            TileSize = 64, TileOverlapMin = 16,
        });
        encoder.LoadWeights(weights);
        float before = weights["encoder.norm_out.weight"].AsReadOnlySpan<float>()[0];

        encoder.Dispose();
        encoder.Dispose();

        Assert.Equal(before, weights["encoder.norm_out.weight"].AsReadOnlySpan<float>()[0]);
        Tensor[] left = encoder.EnumerateWeights().ToArray();
        Assert.Equal(2, left.Length);
        Assert.Same(weights["encoder.norm_out.weight"], left[0]);
        Assert.Same(weights["encoder.norm_out.bias"], left[1]);
        using CpuBackend backend = new();
        Assert.Throws<ObjectDisposedException>(() => encoder.EncodeRgbFrame(backend, new byte[32 * 32 * 3], 32, 32).Dispose());
    }

    internal static void AssertBitEqual(IBackend backend, int channels, int frames, int height, int width)
    {
        using Tensor x = Fill(channels, frames, height, width, seed: height * 31 + width);
        using Tensor expected = HostPadRightBottomReflect(x);
        using Tensor actual = MiniMaxH3VideoVaeEncoder.PadRightBottomReflect(backend, x);
        Assert.Equal(expected.Shape, actual.Shape);
        uint[] want = expected.AsReadOnlySpan<uint>().ToArray();
        uint[] got = actual.AsReadOnlySpan<uint>().ToArray();
        int mismatches = 0;
        for (int i = 0; i < want.Length; i++)
        {
            if (want[i] != got[i]) mismatches++;
        }
        Assert.True(mismatches == 0, $"{mismatches} of {want.Length} padded values differ in their bits at {height}x{width}");
    }

    /// <summary>Random values plus -0, a NaN payload and an infinity, so a copy that goes through float arithmetic would show.</summary>
    private static Tensor Fill(int channels, int frames, int height, int width, int seed)
    {
        Tensor x = new(new TensorShape([1L, channels, frames, height, width]), DType.F32);
        Span<float> v = x.AsSpan<float>();
        Random random = new(seed);
        for (int i = 0; i < v.Length; i++) v[i] = (float)(random.NextDouble() * 4.0 - 2.0);
        Span<uint> bits = x.AsSpan<uint>();
        bits[0] = 0x80000000u;
        if (bits.Length > 1) bits[^1] = 0x7FC01234u;
        if (bits.Length > 2) bits[bits.Length / 2] = 0x7F800000u;
        return x;
    }

    /// <summary>The host loop the encoder used before the pad moved to the backend, copied unchanged.</summary>
    internal static unsafe Tensor HostPadRightBottomReflect(Tensor x)
    {
        int c = (int)x.Shape[1], t = (int)x.Shape[2], h = (int)x.Shape[3], w = (int)x.Shape[4];
        Tensor outT = new Tensor(new TensorShape([1L, c, t, h + 1, w + 1]), DType.F32);
        float* src = (float*)x.DataPointer;
        float* dst = (float*)outT.DataPointer;
        for (long ct = 0; ct < (long)c * t; ct++)
        {
            float* sp = src + ct * h * w;
            float* dp = dst + ct * (h + 1) * (w + 1);
            for (int y = 0; y <= h; y++)
            {
                int sy = y == h ? h - 2 : y;
                for (int xi = 0; xi <= w; xi++)
                {
                    int sx = xi == w ? w - 2 : xi;
                    dp[(long)y * (w + 1) + xi] = sp[(long)sy * w + sx];
                }
            }
        }
        return outT;
    }
}

/// <summary>The same bit-equality on CUDA and Vulkan. Reported as skipped, never passed, when the device does not open.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MiniMaxH3VideoVaeEncoderPadGpuTests
{
    private static readonly (int H, int W)[] Sizes = [(2, 2), (3, 3), (4, 5), (7, 8), (16, 17), (64, 63)];

    [CudaDeviceFact]
    public void TheCudaPadIsBitEqualToTheHostLoop()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        foreach ((int h, int w) in Sizes) MiniMaxH3VideoVaeEncoderPadTests.AssertBitEqual(backend, channels: 4, frames: 3, h, w);
    }

    [VulkanDeviceFact]
    public void TheVulkanPadIsBitEqualToTheHostLoop()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        foreach ((int h, int w) in Sizes) MiniMaxH3VideoVaeEncoderPadTests.AssertBitEqual(backend, channels: 4, frames: 3, h, w);
    }
}
