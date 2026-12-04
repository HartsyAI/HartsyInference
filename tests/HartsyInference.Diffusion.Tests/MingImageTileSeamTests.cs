using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Seam weights of the tiled VAE decode against upstream's crossfade (<c>blend_h</c>, <c>autoencoder_kl_qwenimage.py:900-906</c>,
/// pinned at inclusionAI/Ming-Image@041945f5), on upstream's own geometry: 256 px tiles, 192 px stride, 64 px overlap (32 and 24 and 8 latent).
/// <para>Method: two tiles that disagree by exactly 1 (tile 0 decodes to 0, tile 1 to 1) on one seam. Upstream's blend then equals the
/// crossfade weight <c>x/64</c> across the overlap. The engine's tent blend (<c>VaeTileAccumulator</c>) gives each tile a weight
/// proportional to its ramp, so the output is the normalised weight <c>(x+1)/65</c>. The two differ by <c>1/(o+1)</c> at most, where
/// <c>o</c> is the overlap in pixels. Against tiles that differ by <c>d</c>, the output error scales by <c>d</c>.</para>
/// <para>Engine tiles are decoded tile by tile in row-major order, so call <c>k</c> is tile <c>k</c>; the seam is the first
/// horizontal one, output columns 192 to 384, which both schemes cover with the same two tiles.</para></summary>
public sealed class MingImageTileSeamTests
{
    private const int TileLatent = 32;
    private const int OverlapLatent = 8;
    private const int Scale = 8;
    private const int OverlapPx = OverlapLatent * Scale; // 64

    [Fact]
    public void TentBlend_AcrossTheUpstreamSeam_DiffersFromUpstreamCrossfadeByAtMostOneOverOverlapPlusOne()
    {
        using IBackend cpu = new CpuBackend();
        // One tile row (height 8 latent), two tile columns at latent 0 and 24, covering 56 latent = 448 px.
        using Tensor latent = new(new TensorShape(1, 1, 8, 56), DType.F32);
        int call = 0;

        Tensor blended = VaeTileAccumulator.Decode(cpu, latent, TileLatent, OverlapLatent, DType.F32, Scale, tile =>
        {
            int h = (int)tile.Shape[2] * Scale;
            int w = (int)tile.Shape[3] * Scale;
            Tensor decoded = new(new TensorShape(1, 1, h, w), DType.F32);
            decoded.AsSpan<float>().Fill(call++);
            return decoded;
        }, (h, w) => 0L, outChannels: 1);

        ReadOnlySpan<float> row = blended.AsSpan<float>()[..(int)blended.Shape[3]];
        const int seamStart = 192; // tile 1 starts at latent 24
        double maxDeviation = 0;
        for (int x = 0; x < 2 * 192; x++)
        {
            float engine = row[x];
            // Upstream: tile 0 kept up to px 192, then the crossfade over the 64 px overlap, then tile 1 up to px 384.
            float upstream = x < seamStart ? 0f : x < seamStart + OverlapPx ? (x - seamStart) / (float)OverlapPx : 1f;
            if (x >= seamStart && x < seamStart + OverlapPx)
            {
                // The engine's normalised tent weight at this seam column.
                float expected = (x - seamStart + 1) / (float)(OverlapPx + 1);
                Assert.True(MathF.Abs(engine - expected) <= 1e-5f, $"column {x}: engine {engine}, expected tent weight {expected}.");
            }
            else
            {
                Assert.True(MathF.Abs(engine - upstream) <= 1e-6f, $"column {x}: engine {engine}, upstream {upstream}.");
            }
            maxDeviation = Math.Max(maxDeviation, Math.Abs(engine - upstream));
        }

        // The largest deviation is at the first overlap column: 1/(overlap + 1) = 1/65.
        Assert.True(maxDeviation <= 1.0 / (OverlapPx + 1) + 1e-5, $"max deviation {maxDeviation}");
        Assert.True(maxDeviation >= 1.0 / (OverlapPx + 1) - 1e-5, $"max deviation {maxDeviation} below the expected 1/65");
    }
}
