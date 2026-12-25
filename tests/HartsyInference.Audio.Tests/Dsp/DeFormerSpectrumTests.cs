using HartsyInference.Audio.Models.DeFormer;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>Checks the released checkpoints' spectral layout and inverse using impulses on different channels.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class DeFormerSpectrumTests
{
    [Fact]
    public void RectangularAnalysisIsOrthonormalAndKeepsChannelOrder()
    {
        float[] left = new float[176400];
        float[] right = new float[176400];
        left[4096] = 1;
        right[5120] = -0.5f;
        float[] spectra = DeFormerSpectrum.Encode(left, right);
        const int frames = 174;
        const int plane = 2049 * frames;
        Assert.Equal(4 * plane, spectra.Length);
        // At t=4, the left impulse is centered. The right impulse is at 3/4 of a period.
        Assert.Equal(-1f / 64, spectra[frames + 4], 6);
        Assert.Equal(0f, spectra[plane + frames + 4], 6);
        Assert.Equal(0f, spectra[2 * plane + frames + 4], 6);
        Assert.Equal(-0.5f / 64, spectra[3 * plane + frames + 4], 6);
        Assert.Equal(1f / 64, spectra[6], 6);
    }

    [Fact]
    public void CenteredReconstructionPreservesBothEdges()
    {
        float[] left = new float[176400];
        float[] right = new float[176400];
        left[0] = 0.75f;
        left[^1] = -0.375f;
        right[1] = 0.625f;
        right[^2] = -0.5f;
        (float[] l, float[] r) = DeFormerSpectrum.Decode(DeFormerSpectrum.Encode(left, right));
        Assert.Equal(left.Length, l.Length);
        Assert.Equal(right.Length, r.Length);
        for (int i = 0; i < left.Length; i++)
        {
            Assert.Equal(left[i], l[i], 5);
            Assert.Equal(right[i], r[i], 5);
        }
    }
}
