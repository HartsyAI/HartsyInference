using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Streaming;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The slots of <see cref="CameraFrameWindow"/> and <see cref="FrameKvCache.DropFrames"/>, and the matrices of <see cref="CameraProjections"/>. Every
/// frame's keys and camera carry its index, so a slot tells which frame it holds. Upstream's own window is checked by
/// <see cref="Parity.PixVidWorldParityTests"/>.</summary>
public sealed class CameraFrameWindowTests
{
    private const int Tokens = 3, Width = 2;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheFirstFramesStayAndTheNewestFollow(bool bf16)
    {
        using CpuBackend cpu = new();
        using CameraFrameWindow window = new(cpu, layers: 2, maxFrames: 5, sinkFrames: 2, bf16 ? DType.BF16 : null);
        int[][] expected = [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 3, 4, 5], [0, 1, 4, 5, 6], [0, 1, 5, 6, 7]];
        for (int f = 0; f < expected.Length; f++)
        {
            int slot = window.Admit(f, [CameraOf(f)]);
            Assert.Equal(Math.Min(f, 4), slot);
            Write(window, slot, f);

            Assert.Equal(expected[f], Held(window));
        }
        Assert.Equal((5, 8), (window.Length, window.End));
    }

    /// <summary>A finished frame and a new one in one pass: the window makes room for the new one only, and both end up at its end.</summary>
    [Fact]
    public void AFrameThatRunsAgainKeepsItsPlaceBeforeTheNewOne()
    {
        using CpuBackend cpu = new();
        using CameraFrameWindow window = new(cpu, layers: 1, maxFrames: 4, sinkFrames: 1);
        for (int f = 0; f < 4; f++) Write(window, window.Admit(f, [CameraOf(f)]), f);

        int slot = window.Admit(3, [CameraOf(3), CameraOf(4)]);

        Assert.Equal((2, 4, 5), (slot, window.Length, window.End));
        Write(window, slot + 1, 4);
        Assert.Equal([0, 2, 3, 4], Held(window));
        Assert.Equal(3, window.Admit(4, [CameraOf(4)]));
        Assert.Equal([0, 2, 3, 4], Held(window));
    }

    [Fact]
    public void FramesThatDoNotContinueTheStreamAreRefused()
    {
        using CpuBackend cpu = new();
        using CameraFrameWindow window = new(cpu, layers: 1, maxFrames: 3, sinkFrames: 1);
        Assert.Throws<ArgumentException>(() => window.Admit(1, [CameraOf(1)]));
        window.Admit(0, [CameraOf(0), CameraOf(1)]);
        Assert.Throws<ArgumentException>(() => window.Admit(3, [CameraOf(3)]));
        Assert.Throws<ArgumentException>(() => window.Admit(0, [CameraOf(0)]));
        Assert.Throws<ArgumentException>(() => window.Admit(2, [CameraOf(2), CameraOf(3), CameraOf(4)]));
        Assert.Equal((2, 2), (window.Length, window.End));
    }

    [Fact]
    public void ADroppedFrameLeavesAnEmptySlotAtTheEnd()
    {
        using CpuBackend cpu = new();
        using FrameKvCache cache = new(cpu, layers: 1, maxFrames: 3);
        for (int f = 0; f < 3; f++) cache.Set(0, f, Rows(f), Rows(-f));

        cache.DropFrames(0, 1);

        Assert.True(cache.Has(0, 0) && cache.Has(0, 1) && !cache.Has(0, 2));
        Assert.Equal([1f, -1f, 2f, -2f], [First(cache.Keys(0, 0)), First(cache.Values(0, 0)), First(cache.Keys(0, 1)), First(cache.Values(0, 1))]);
        Assert.Throws<InvalidOperationException>(() => cache.JoinPrefix(0, 2));
        using FrameKvCache offloaded = new(cpu, layers: 1, maxFrames: 3, offload: true);
        Assert.Throws<NotSupportedException>(() => offloaded.DropFrames(0, 1));
    }

    [Fact]
    public void AProjectionTimesItsInverseIsTheIdentity()
    {
        double[] projection = new double[16], inverse = new double[16];
        CameraProjections.Compute(Turned(0.7f, 1.5f), Turned(-0.2f, -3f), projection, inverse);

        for (int r = 0; r < 4; r++)
        {
            for (int c = 0; c < 4; c++)
            {
                double sum = 0;
                for (int i = 0; i < 4; i++) sum += projection[4 * r + i] * inverse[4 * i + c];
                Assert.Equal(r == c ? 1 : 0, sum, 6);
            }
        }
    }

    /// <summary>Seen from itself a camera is at the origin, so only the lens is left.</summary>
    [Fact]
    public void TheNewestFramesProjectionIsItsLens()
    {
        double[] projection = new double[16], inverse = new double[16];
        FrameCamera camera = Turned(0.7f, 1.5f);
        CameraProjections.Compute(camera, camera, projection, inverse);

        double[] lens = [0.5, 0, 0.1, 0, 0, 0.9, -0.2, 0, 0, 0, 1, 0, 0, 0, 0, 1];
        for (int i = 0; i < 16; i++) Assert.Equal(lens[i], projection[i], 6);
    }

    private static FrameCamera Turned(float angle, float shift)
    {
        (float sin, float cos) = MathF.SinCos(angle);
        return new FrameCamera([cos, 0, sin, shift, 0, 1, 0, 2 * shift, -sin, 0, cos, 0.3f, 0, 0, 0, 1], 0.5f, 0.9f, 0.6f, 0.3f);
    }

    private static FrameCamera CameraOf(int frame) => new([1, 0, 0, frame, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 1, 1);

    private static void Write(CameraFrameWindow window, int slot, int frame)
    {
        for (int layer = 0; layer < window.Keys.Layers; layer++) window.Keys.Set(layer, slot, Rows(frame), Rows(100 + frame));
    }

    // The frame in every slot, after checking that the keys, the values and the camera of a slot agree in every layer.
    private static int[] Held(CameraFrameWindow window)
    {
        int[] frames = new int[window.Length];
        for (int slot = 0; slot < frames.Length; slot++)
        {
            frames[slot] = (int)window.Camera(slot).WorldToCamera.Span[3];
            for (int layer = 0; layer < window.Keys.Layers; layer++)
            {
                Assert.All(Floats(window.Keys.Keys(layer, slot)), value => Assert.Equal(frames[slot], value));
                Assert.All(Floats(window.Keys.Values(layer, slot)), value => Assert.Equal(100 + frames[slot], value));
            }
        }
        return frames;
    }

    // A window stored in BF16 hands most slots back in BF16; these small whole numbers are exact in it.
    private static float[] Floats(Tensor stored)
    {
        if (stored.DType == DType.F32) return stored.AsReadOnlySpan<float>().ToArray();
        using Tensor wide = stored.CastTo(DType.F32);
        return wide.AsReadOnlySpan<float>().ToArray();
    }

    private static float First(Tensor tensor) => tensor.AsReadOnlySpan<float>()[0];

    private static Tensor Rows(float value)
    {
        Tensor rows = new(new TensorShape(Tokens, Width), DType.F32);
        rows.AsSpan<float>().Fill(value);
        return rows;
    }
}
