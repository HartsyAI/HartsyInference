using HartsyInference.Audio.Dsp.Spectral;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary><see cref="TorchStft"/> against a direct DFT of the reflect-padded, Hann-windowed frames: no model and no reference files.</summary>
public sealed class TorchStftTests
{
    private static float[] Signal(int length)
    {
        Random random = new(11);
        float[] x = new float[length];
        for (int i = 0; i < length; i++) x[i] = (float)(random.NextDouble() * 2 - 1);
        return x;
    }

    /// <summary>Torch's centred, reflect-padded frames, spelled out: padded[i] = x[reflect(i - pad)] with the edge sample not repeated.</summary>
    private static (double[] Re, double[] Im, int Frames) Naive(float[] x, int nFft, int hop)
    {
        int pad = nFft / 2, n = x.Length;
        int Reflect(int i) { if (i < 0) i = -i; if (i >= n) i = 2 * (n - 1) - i; return i; }
        int frames = 1 + n / hop, bins = nFft / 2 + 1;
        double[] re = new double[frames * bins], im = new double[frames * bins];
        for (int f = 0; f < frames; f++)
            for (int k = 0; k < bins; k++)
            {
                double sr = 0, si = 0;
                for (int m = 0; m < nFft; m++)
                {
                    double w = 0.5 - 0.5 * Math.Cos(2 * Math.PI * m / nFft);   // periodic Hann
                    double v = x[Reflect(f * hop + m - pad)] * w;
                    sr += v * Math.Cos(2 * Math.PI * k * m / nFft);
                    si -= v * Math.Sin(2 * Math.PI * k * m / nFft);
                }
                re[f * bins + k] = sr;
                im[f * bins + k] = si;
            }
        return (re, im, frames);
    }

    [Theory]
    [InlineData(40, 8, 4)]
    [InlineData(37, 16, 8)]   // a length that is not a whole number of hops
    public void MatchesADirectDft_IncludingTheFramesAtBothEdges(int length, int nFft, int hop)
    {
        float[] x = Signal(length);

        int frames = TorchStft.Forward(x, nFft, hop, out float[] re, out float[] im);

        (double[] expectedRe, double[] expectedIm, int expectedFrames) = Naive(x, nFft, hop);
        Assert.Equal(expectedFrames, frames);
        for (int i = 0; i < re.Length; i++)
        {
            Assert.Equal(expectedRe[i], re[i], 4);
            Assert.Equal(expectedIm[i], im[i], 4);
        }
    }

    [Fact]
    public void TheRightEdgeIsMirroredNearestSampleFirst()
    {
        // Frame f holds padded[f*hop .. f*hop + nFft); with n = 8, nFft = 8, hop = 4 the last frame (index 2) covers padded[8..16) = x[4..8) then x[6], x[5], x[4], x[3].
        float[] x = [0, 1, 2, 3, 4, 5, 6, 7];
        float[] ramp = x;

        int frames = TorchStft.Forward(ramp, 8, 4, out float[] re, out float[] im);

        Assert.Equal(3, frames);
        // The DC bin of the last frame is the windowed sum of [4,5,6,7,6,5,4,3]; mirrored the other way round ([4,5,6,7,3,4,5,6]) it would be a different number.
        double[] window = Enumerable.Range(0, 8).Select(m => 0.5 - 0.5 * Math.Cos(2 * Math.PI * m / 8)).ToArray();
        double[] frame = [4, 5, 6, 7, 6, 5, 4, 3];
        double expected = frame.Select((v, m) => v * window[m]).Sum();
        Assert.Equal(expected, re[2 * 5 + 0], 4);
        Assert.Equal(0.0, im[2 * 5 + 0], 4);
    }

    [Fact]
    public void RefusesAClipTooShortToReflectAndSizesThatAreNotEven()
    {
        Assert.Throws<ArgumentException>(() => TorchStft.Forward(new float[4], 8, 4, out _, out _));
        Assert.Throws<ArgumentException>(() => TorchStft.Forward(new float[40], 7, 4, out _, out _));
        Assert.Throws<ArgumentException>(() => TorchStft.Forward(new float[40], 8, 0, out _, out _));
    }
}
