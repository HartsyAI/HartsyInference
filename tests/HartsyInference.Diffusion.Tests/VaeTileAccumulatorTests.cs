using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Overlapping-tile blending in <see cref="VaeTileAccumulator"/> on synthetic tiles. No weights and no environment
/// gate, so these run on every CPU pass; the Ming-Image real-file decode is separate.</summary>
public sealed class VaeTileAccumulatorTests
{
    private const int Scale = 2;
    private const int TileLatent = 4;
    private const int OverlapLatent = 2;

    /// <summary>A 6×6 latent with two channels: two tiles per axis (latent rows 0..4 and 2..6), so every seam is a real blend.</summary>
    private static Tensor Latent() => ZImageTinyFixture.Fill(new TensorShape(1, 2, 6, 6), seed: 71);

    /// <summary>A synthetic tile decoder. Output channel <c>j</c> is latent channel <c>spec[j].Source</c>, upsampled by the spatial
    /// scale, times <c>Gain</c> plus <c>Bias</c>. Values differ from tile to tile, so the overlaps carry real blends.</summary>
    private static Func<Tensor, Tensor> SyntheticDecoder(params (int Source, float Gain, float Bias)[] spec) => tile =>
    {
        int batch = (int)tile.Shape[0];
        int tileChannels = (int)tile.Shape[1];
        int h = (int)tile.Shape[2];
        int w = (int)tile.Shape[3];
        int outH = h * Scale;
        int outW = w * Scale;
        Tensor output = new(new TensorShape(batch, spec.Length, outH, outW), DType.F32);
        ReadOnlySpan<float> src = tile.AsSpan<float>();
        Span<float> dst = output.AsSpan<float>();
        for (int b = 0; b < batch; b++)
            for (int j = 0; j < spec.Length; j++)
                for (int y = 0; y < outH; y++)
                    for (int x = 0; x < outW; x++)
                    {
                        float v = src[((b * tileChannels + spec[j].Source) * h + y / Scale) * w + x / Scale];
                        dst[((b * spec.Length + j) * outH + y) * outW + x] = v * spec[j].Gain + spec[j].Bias;
                    }
        return output;
    };

    private static Tensor Decode(IBackend backend, Func<Tensor, Tensor> decoder, int outChannels) =>
        VaeTileAccumulator.Decode(backend, Latent(), TileLatent, OverlapLatent, DType.F32, Scale, decoder, (h, w) => 0L, outChannels);

    /// <summary>Asserts channel <paramref name="ca"/> of <paramref name="a"/> equals channel <paramref name="cb"/> of <paramref name="b"/>
    /// bit for bit (batch 1, so a channel is one contiguous plane).</summary>
    private static void AssertChannelEqual(Tensor a, int ca, Tensor b, int cb)
    {
        int plane = (int)(a.Shape[2] * a.Shape[3]);
        ReadOnlySpan<float> sa = a.AsSpan<float>().Slice(ca * plane, plane);
        ReadOnlySpan<float> sb = b.AsSpan<float>().Slice(cb * plane, plane);
        Assert.True(sa.SequenceEqual(sb), $"channel {ca} of the first output differs from channel {cb} of the second.");
    }

    [Fact]
    public void AlphaChannel_BlendsExactlyLikeAnRgbChannel_AcrossTileSeams()
    {
        using IBackend cpu = new CpuBackend();

        // Run A puts alpha in slot 3. Run B swaps slots 2 and 3, so its blue is A's alpha and its alpha is A's blue.
        // Every slot goes through the same tent weights, so the swap must come out exactly.
        (int, float, float)[] specA = [(0, 1f, 0f), (1, 2f, 0.5f), (0, -3f, 1f), (1, 4f, -1.5f)];
        (int, float, float)[] specB = [(0, 1f, 0f), (1, 2f, 0.5f), (1, 4f, -1.5f), (0, -3f, 1f)];

        Tensor a = Decode(cpu, SyntheticDecoder(specA), outChannels: 4);
        Tensor b = Decode(cpu, SyntheticDecoder(specB), outChannels: 4);

        Assert.Equal(4, a.Shape[1]);
        Assert.Equal(12, a.Shape[2]);
        Assert.Equal(12, a.Shape[3]);
        AssertChannelEqual(a, 0, b, 0);
        AssertChannelEqual(a, 1, b, 1);
        AssertChannelEqual(a, 2, b, 3);
        AssertChannelEqual(a, 3, b, 2);
    }

    [Fact]
    public void FourthChannel_DoesNotChangeTheRgbChannels()
    {
        using IBackend cpu = new CpuBackend();
        (int, float, float)[] rgb = [(0, 1f, 0f), (1, 2f, 0.5f), (0, -3f, 1f)];
        (int, float, float)[] rgba = [(0, 1f, 0f), (1, 2f, 0.5f), (0, -3f, 1f), (1, 4f, -1.5f)];

        Tensor three = Decode(cpu, SyntheticDecoder(rgb), outChannels: 3);
        Tensor four = Decode(cpu, SyntheticDecoder(rgba), outChannels: 4);

        for (int c = 0; c < 3; c++)
            AssertChannelEqual(three, c, four, c);
    }

    [Fact]
    public void OutChannels_BelowOne_IsRefused()
    {
        using IBackend cpu = new CpuBackend();
        Assert.Throws<ArgumentOutOfRangeException>(() => Decode(cpu, SyntheticDecoder((0, 1f, 0f)), outChannels: 0));
    }
}
