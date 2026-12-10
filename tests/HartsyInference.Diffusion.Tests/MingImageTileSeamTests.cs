using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The engine's tent blend across one tile seam, against a crossfade written by hand from upstream's <c>blend_h</c>
/// (<c>autoencoder_kl_qwenimage.py:900-906</c>, pinned at 041945f5), on upstream's tile geometry: 256 px tiles, 192 px stride, 64 px
/// overlap. Upstream never tiles the VAE (<c>use_tiling = False</c>, <c>autoencoder_kl_qwenimage.py:725</c>, and no caller enables it),
/// so the crossfade is not upstream's output. The test compares two blends of the same two tiles.
/// <para>Method: two tiles that disagree by exactly 1 (tile 0 decodes to 0, tile 1 to 1) on one seam. The crossfade gives <c>x/64</c>
/// across the overlap. The engine's tent blend gives the normalised weight <c>(x+1)/65</c>. They differ by <c>1/(overlap+1)</c> at most;
/// for tiles that differ by <c>d</c>, the difference scales by <c>d</c>.</para>
/// <para>Engine tiles are decoded in row-major order, so call <c>k</c> is tile <c>k</c>. The seam is the first horizontal one, columns
/// 192 to 384, which both schemes cover with the same two tiles.</para></summary>
public sealed class MingImageTileSeamTests
{
    private const int TileLatent = 32;
    private const int OverlapLatent = 8;
    private const int Scale = 8;
    private const int OverlapPx = OverlapLatent * Scale; // 64

    [Fact]
    public void TentBlend_OnASeam_DiffersFromAHandWrittenUpstreamStyleCrossfadeByAtMostOneOverOverlapPlusOne()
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
