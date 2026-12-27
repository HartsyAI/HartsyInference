using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MiniMax-H3 video VAE encoder end to end (<c>EncodeRgbFrame</c> through every stage, the four reflect pads, the tile
/// blend and the latent normalisation) on the tiny seeded Duo encoder weights. The pads now run on the backend and the encoder frees
/// each pad's source before the downsample. The reference is the same encode, in the same run on the same backend, with the old host
/// loop swapped in through <see cref="MiniMaxH3VideoVaeEncoder.SpatialPad"/>: the two latents must be equal bit for bit.</summary>
/// <remarks>The input is 80 x 48: two 64-pixel tiles across with a 16-pixel overlap, one down, so the width blend runs; the height
/// reaches the last pad at 6 and the width at 4.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3VideoVaeEncoderEndToEndTests(ITestOutputHelper output)
{
    internal const int Width = 80, Height = 48;

    [Fact]
    public void SampledPrefixKeepsTheFullNoiseStrideAndBothRoundingSteps()
    {
        using MiniMaxH3VideoVaeEncoder encoder = new(new MiniMaxH3VideoVaeConfig
        {
            LatentChannels = 2,
            LatentsMean = [0.2f, -0.15f],
            LatentsStd = [0.87f, 1.25f]
        });
        using Tensor moments = new(new TensorShape([1L, 4, 3, 1, 1]), DType.F32);
        using Tensor noise = new(new TensorShape([1L, 2, 5, 1, 1]), DType.F32);
        float[] distribution = [0.33331f, 0.5f, 0, -0.66665f, 1.10159f, 0, -99, 0.6f, 0, -0.7f, 50, 0];
        float[] draws = [-1, 1.314f, 0, 0, 0, -0.65f, 0.0002f, 0, 0, 0];
        distribution.CopyTo(moments.AsSpan<float>());
        draws.CopyTo(noise.AsSpan<float>());
        using Tensor result = encoder.SamplePrefix(moments, noise, 2);
        // NumPy F32, variance clamped before exponentiation, then FP16, normalize, BF16 nearest even.
        Assert.Equal(new float[] { 0.1533203125f, 2.390625f, -0.78125f, 4.53125f }, result.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void SampledPrefixChecksTheInputAndNoiseBeforeUsingWeights()
    {
        using CpuBackend backend = new();
        using MiniMaxH3VideoVaeEncoder encoder = new();
        using Tensor noise = new(new TensorShape([1L, 24, 7, 2, 2]), DType.F32);
        byte[] frame = new byte[32 * 32 * 3];
        Assert.Throws<ArgumentException>(() => encoder.EncodeSampledPrefix(backend, frame, 64, 64, noise, 5));
        Assert.Throws<ArgumentException>(() => encoder.EncodeSampledPrefix(backend, new byte[64 * 64 * 3], 64, 64, noise, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => encoder.EncodeSampledPrefix(backend, frame, 32, 32, noise, 6));
        Assert.Throws<OperationCanceledException>(() => encoder.EncodeSampledPrefix(backend, frame, 32, 32, noise, 5, new CancellationToken(true)));
    }

    [Fact]
    public void TheLatentIsBitEqualToTheHostPadEncoderAndEveryIntermediateIsDisposedOnce()
    {
        using SafeTensorsLoader weights = OpenWeights();
        using CpuBackend backend = new();
        byte[] rgb = Frame();

        byte[] reference = EncodeBytes(backend, weights, hostPad: true);

        MiniMaxH3VideoVaeEncoder encoder = BuildEncoder(weights, hostPad: false);
        Tensor latent;
        List<string> leaks;
        int created;
        using (TensorFaultProbe probe = new())
        {
            latent = encoder.EncodeRgbFrame(backend, rgb, Width, Height);
            // The convolutions' lazily built weight forms belong to the encoder; releasing it accounts for them too.
            encoder.Dispose();
            leaks = probe.Leaks(latent);
            created = probe.Created.Count;
        }
        using (latent)
        {
            Assert.Equal((1L, 24L, 1L, (long)Height / 16, (long)Width / 16),
                (latent.Shape[0], latent.Shape[1], latent.Shape[2], latent.Shape[3], latent.Shape[4]));
            output.WriteLine($"{created} tensors tracked");
            // Disposed exactly once each: a double dispose shows here, and a read of a disposed tensor throws on the CPU.
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            Assert.True(created > 40, $"the probe saw only {created} tensors.");
            AssertBitEqual(reference, latent.AsReadOnlySpan<byte>().ToArray(), "CPU");
        }
        Assert.Throws<ObjectDisposedException>(() => encoder.EncodeRgbFrame(backend, rgb, Width, Height).Dispose());
    }

    /// <summary>One encode of <see cref="Frame"/> with the backend pad or the old host-loop pad; returns the latent's raw bytes.</summary>
    internal static byte[] EncodeBytes(IBackend backend, SafeTensorsLoader weights, bool hostPad)
    {
        MiniMaxH3VideoVaeEncoder encoder = BuildEncoder(weights, hostPad);
        try
        {
            using Tensor latent = encoder.EncodeRgbFrame(backend, Frame(), Width, Height);
            byte[] bytes = latent.AsReadOnlySpan<byte>().ToArray();
            backend.FreeWeights(encoder.EnumerateWeights());
            return bytes;
        }
        finally
        {
            encoder.Dispose();
        }
    }

    internal static void AssertBitEqual(byte[] expected, byte[] actual, string where)
    {
        Assert.Equal(expected.Length, actual.Length);
        int differing = 0;
        for (int i = 0; i < expected.Length; i += 4)
        {
            if (BitConverter.ToUInt32(expected, i) != BitConverter.ToUInt32(actual, i)) differing++;
        }
        Assert.True(differing == 0, $"{where}: {differing} of {expected.Length / 4} latent values differ from the host-pad encode");
    }

    /// <summary>The tiny Duo encoder: release layout (16x spatial, 4x temporal, reflect padding, per-frame GroupNorm), seeded weights.
    /// <paramref name="hostPad"/> swaps in the host loop the encoder used before the pad moved to the backend.</summary>
    internal static MiniMaxH3VideoVaeEncoder BuildEncoder(SafeTensorsLoader weights, bool hostPad)
    {
        MiniMaxH3VideoVaeConfig config = new()
        {
            EncoderChannelMult = [1, 1, 1, 1, 2], EncoderSpaceDown = [2, 2, 2, 2, 1], EncoderTimeDown = [1, 2, 2, 1, 1], EncoderResBlocks = 1,
            TileSize = 64, TileOverlapMin = 16,
        };
        MiniMaxH3VideoVaeEncoder encoder = hostPad
            ? new(config) { SpatialPad = static (_, x) => MiniMaxH3VideoVaeEncoderPadTests.HostPadRightBottomReflect(x) }
            : new(config);
        encoder.LoadWeights(weights.GetAllTensors());
        return encoder;
    }

    internal static SafeTensorsLoader OpenWeights()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo", "duo_l3_reference_weights.safetensors"));
        return loader;
    }

    /// <summary>A deterministic RGB24 frame with structure on both axes.</summary>
    internal static byte[] Frame()
    {
        byte[] rgb = new byte[Width * Height * 3];
        Random random = new(1683);
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                int i = (y * Width + x) * 3;
                rgb[i] = (byte)(x * 3 + random.Next(16));
                rgb[i + 1] = (byte)(y * 5 + random.Next(16));
                rgb[i + 2] = (byte)((x ^ y) * 7 + random.Next(16));
            }
        }
        return rgb;
    }
}

/// <summary>The same encode on CUDA. The claim of this PR is that the backend pad changes no bits, so the CUDA latent must equal,
/// bit for bit, the CUDA latent with the old host-loop pad. Against the CPU it is held to the bound
/// <c>DuoReferenceEncodeRealWeightParityTests.TheCudaEncodeIsExactF32OnADefaultBackend</c> uses for this encoder (relRMS 1e-5), under the
/// same <see cref="ExactGemmScope"/> the wired Duo encode (<c>DuoReferenceImage.EncodeLatent</c>) runs in. Without the scope CUDA's
/// default TF32 GEMMs put the latent near 8e-4 relRMS from the CPU (RTX 3060, PR 1683 round 3); that is the TF32 gap, not the pad.
/// Reported as skipped, never passed, when no CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3VideoVaeEncoderEndToEndGpuTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void TheCudaEncodeIsBitEqualToTheHostPadEncodeAndMatchesTheCpu()
    {
        using SafeTensorsLoader weights = MiniMaxH3VideoVaeEncoderEndToEndTests.OpenWeights();
        byte[] cpu;
        using (CpuBackend backend = new()) cpu = MiniMaxH3VideoVaeEncoderEndToEndTests.EncodeBytes(backend, weights, hostPad: false);

        byte[] hostPad, devicePad, hostPadExact, devicePadExact;
        using (IBackend cuda = GpuDevices.OpenCuda())
        {
            hostPad = MiniMaxH3VideoVaeEncoderEndToEndTests.EncodeBytes(cuda, weights, hostPad: true);
            devicePad = MiniMaxH3VideoVaeEncoderEndToEndTests.EncodeBytes(cuda, weights, hostPad: false);
            using (new ExactGemmScope(cuda))
            {
                hostPadExact = MiniMaxH3VideoVaeEncoderEndToEndTests.EncodeBytes(cuda, weights, hostPad: true);
                devicePadExact = MiniMaxH3VideoVaeEncoderEndToEndTests.EncodeBytes(cuda, weights, hostPad: false);
            }
        }

        MiniMaxH3VideoVaeEncoderEndToEndTests.AssertBitEqual(hostPad, devicePad, "CUDA, default GEMMs");
        MiniMaxH3VideoVaeEncoderEndToEndTests.AssertBitEqual(hostPadExact, devicePadExact, "CUDA, exact F32 GEMMs");

        double tf32 = RelRms(devicePad, cpu), exact = RelRms(devicePadExact, cpu);
        output.WriteLine($"CUDA vs CPU relRMS: default GEMMs {tf32:E2}, exact F32 GEMMs {exact:E2}");
        Assert.True(exact <= 1e-5, $"exact-F32 CUDA vs CPU relRMS {exact:E2}");
    }

    private static double RelRms(byte[] actualBytes, byte[] expectedBytes)
    {
        ReadOnlySpan<float> actual = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(actualBytes);
        ReadOnlySpan<float> expected = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(expectedBytes);
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"latent value {i} is not finite");
            double d = actual[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / norm);
    }
}
