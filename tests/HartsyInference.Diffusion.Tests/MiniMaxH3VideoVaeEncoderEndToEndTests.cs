using System.Security.Cryptography;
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
/// blend and the latent normalisation) on the tiny seeded Duo encoder weights. The pads run on the backend and the encoder frees
/// each pad's source before the downsample; this holds the latent to the bits the host-loop pad gave, and checks every tensor the
/// encode creates is disposed exactly once.</summary>
/// <remarks>The input is 80 x 48: two 64-pixel tiles across with a 16-pixel overlap, one down, so the width blend runs; the height
/// reaches the last pad at 6 (even) and the width at 4.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3VideoVaeEncoderEndToEndTests(ITestOutputHelper output)
{
    internal const int Width = 80, Height = 48;

    /// <summary>SHA-256 of the latent's raw F32 bytes, captured with the encoder as it was before the pad moved to the backend
    /// (<c>MiniMaxH3VideoVaeEncoder.cs</c> at 29eed06c7, host-loop pad, source freed after the downsample): that file was checked out
    /// over this branch, the test project rebuilt, and the same weights, config and frame encoded on the CPU backend.</summary>
    private const string PrePrLatentSha256 = "7B888C0AD77388C08539E53F929F6C68894613FAB0D129031C8859B7D857989C";

    [Fact]
    public void TheLatentIsBitEqualToTheHostPadEncoderAndEveryIntermediateIsDisposedOnce()
    {
        using SafeTensorsLoader weights = OpenWeights();
        MiniMaxH3VideoVaeEncoder encoder = BuildEncoder(weights);
        using CpuBackend backend = new();
        byte[] rgb = Frame();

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
            string hash = Convert.ToHexString(SHA256.HashData(latent.AsReadOnlySpan<byte>()));
            output.WriteLine($"latent sha256 {hash}; {created} tensors tracked");
            // Disposed exactly once each: a double dispose or a tensor read after its dispose would fail here or throw above.
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            Assert.True(created > 40, $"the probe saw only {created} tensors.");
            Assert.Equal(PrePrLatentSha256, hash);
        }
        Assert.Throws<ObjectDisposedException>(() => encoder.EncodeRgbFrame(backend, rgb, Width, Height).Dispose());
    }

    /// <summary>The tiny Duo encoder: release layout (16x spatial, 4x temporal, reflect padding, per-frame GroupNorm), seeded weights.</summary>
    internal static MiniMaxH3VideoVaeEncoder BuildEncoder(SafeTensorsLoader weights)
    {
        MiniMaxH3VideoVaeEncoder encoder = new(new MiniMaxH3VideoVaeConfig
        {
            EncoderChannelMult = [1, 1, 1, 1, 2], EncoderSpaceDown = [2, 2, 2, 2, 1], EncoderTimeDown = [1, 2, 2, 1, 1], EncoderResBlocks = 1,
            TileSize = 64, TileOverlapMin = 16,
        });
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

/// <summary>The same encode on CUDA against the CPU encode, held to the relRMS bound the Duo reference-encode tests use (1e-5).
/// Reported as skipped, never passed, when no CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MiniMaxH3VideoVaeEncoderEndToEndGpuTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void TheCudaEncodeMatchesTheCpuEncode()
    {
        float[] cpu, gpu;
        using (CpuBackend backend = new()) cpu = Encode(backend);
        using (IBackend cuda = GpuDevices.OpenCuda()) gpu = Encode(cuda);

        Assert.Equal(cpu.Length, gpu.Length);
        double diff = 0, norm = 0, maxAbs = 0;
        for (int i = 0; i < cpu.Length; i++)
        {
            double d = gpu[i] - cpu[i];
            diff += d * d;
            norm += (double)cpu[i] * cpu[i];
            maxAbs = Math.Max(maxAbs, Math.Abs(d));
        }
        double relRms = Math.Sqrt(diff / norm);
        output.WriteLine($"CUDA vs CPU encode: relRMS {relRms:E2}, max |diff| {maxAbs:E2}");
        Assert.True(gpu.All(float.IsFinite), "the CUDA latent holds a non-finite value");
        Assert.True(relRms <= 1e-5, $"relRMS {relRms:E2}");
    }

    private static float[] Encode(IBackend backend)
    {
        using SafeTensorsLoader weights = MiniMaxH3VideoVaeEncoderEndToEndTests.OpenWeights();
        MiniMaxH3VideoVaeEncoder encoder = MiniMaxH3VideoVaeEncoderEndToEndTests.BuildEncoder(weights);
        try
        {
            using Tensor latent = encoder.EncodeRgbFrame(backend, MiniMaxH3VideoVaeEncoderEndToEndTests.Frame(),
                MiniMaxH3VideoVaeEncoderEndToEndTests.Width, MiniMaxH3VideoVaeEncoderEndToEndTests.Height);
            float[] values = latent.AsReadOnlySpan<float>().ToArray();
            backend.FreeWeights(encoder.EnumerateWeights());
            return values;
        }
        finally
        {
            encoder.Dispose();
        }
    }
}
