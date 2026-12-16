using HartsyInference.Audio.Dsp.Loudness;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The two block layouts of <see cref="Bs1770Loudness.Integrated"/>: pyloudnorm's whole blocks (the default, which LongCat's normalisation relies on) and
/// descript audiotools' zero-padded tail block (what the DAC-family codecs normalise with). Expected values come from pyloudnorm 0.1.1 and from an
/// emulation of audiotools' <c>Meter</c> (<c>julius</c> unfold with the tail padded, the clip padded to half a second) on the same float32 signal, run by
/// <c>tests/python-reference/irodori/loudness_cases.py</c> on 2026-12-16; audiotools itself was not run (it needs torchaudio, which is not installed here).</summary>
public sealed class Bs1770TailBlockTests
{
    private const int Rate = 48_000;

    // n, pyloudnorm (whole blocks), audiotools layout (NaN: pyloudnorm refuses a clip under 0.4 s).
    [Theory]
    [InlineData(188_640, -13.929801297386295, -13.959608409276091)]
    [InlineData(187_200, -13.929801297386295, -13.929801297386295)]
    [InlineData(24_000, -13.538711930400092, -13.538711930400092)]
    [InlineData(31_000, -13.511963053629989, -13.662425940296817)]
    [InlineData(20_000, -13.609881304864304, -14.028618870501406)]
    [InlineData(12_000, double.NaN, -16.7147536139264)]
    public void Layouts_MatchTheirReferences(int length, double wholeBlocks, double zeroPaddedTail)
    {
        float[] signal = Signal(length);
        if (!double.IsNaN(wholeBlocks))
        {
            Assert.Equal(wholeBlocks, Bs1770Loudness.Integrated(signal, Rate), 1e-4);
        }
        else
        {
            Assert.Throws<ArgumentException>(() => Bs1770Loudness.Integrated(signal, Rate));
        }
        Assert.Equal(zeroPaddedTail, Bs1770Loudness.Integrated(signal, Rate, zeroPaddedTailBlock: true), 1e-4);
    }

    private static float[] Signal(int length)
    {
        float[] x = new float[length];
        for (int i = 0; i < length; i++)
        {
            double t = (double)i / Rate;
            x[i] = (float)(0.3 * Math.Sin(2 * Math.PI * 220 * t) + 0.1 * Math.Sin(2 * Math.PI * 3100 * t) * (1 + Math.Sin(2 * Math.PI * 0.7 * t)) / 2);
        }
        return x;
    }
}
