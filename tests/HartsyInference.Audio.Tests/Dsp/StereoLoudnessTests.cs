using HartsyInference.Audio.Dsp.Loudness;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The stereo loudness at 48 kHz and the soft clipper. AceFlashDecoderTests checks both against a reference master.</summary>
public sealed class StereoLoudnessTests
{
    /// <summary>ITU-R BS.1770: a 997 Hz sine at full scale in one front channel reads -3.01 LKFS.</summary>
    [Fact]
    public void AFullScaleSineInOneChannel_ReadsTheStandardsValue()
    {
        float[] sine = Sine(1.0), silence = new float[sine.Length];
        Assert.Equal(-3.01, Bs1770Loudness.IntegratedStereo48k(sine, silence), 0.01);
        Assert.Equal(0.0, Bs1770Loudness.IntegratedStereo48k(sine, sine), 0.01);
    }

    [Fact]
    public void SilenceAndNothing_AreGatedOut()
    {
        Assert.Equal(double.NegativeInfinity, Bs1770Loudness.IntegratedStereo48k(new float[50_000], new float[50_000]));
        Assert.Equal(double.NegativeInfinity, Bs1770Loudness.IntegratedStereo48k([], []));
    }

    [Fact]
    public void ASampleThatIsNotFinite_IsRefused() =>
        Assert.Throws<InvalidOperationException>(() => Bs1770Loudness.IntegratedStereo48k([0f, float.NaN], [0f, 0f]));

    [Fact]
    public void TheSoftClip_LeavesQuietAudioAlone_AndHoldsLoudAudioUnderTheCeiling()
    {
        float[] quiet = Sine(0.5), loud = Sine(1.0), before = [.. quiet];
        OversampledSoftClip.Apply(quiet, 1f, -2.0, -0.01);
        OversampledSoftClip.Apply(loud, 3f, -2.0, -0.01);
        for (int i = 1000; i < quiet.Length - 1000; i++) Assert.Equal(before[i], quiet[i], 1e-3f);
        Assert.InRange(loud.Skip(1000).SkipLast(1000).Max(MathF.Abs), 0.9f, 1.0f);
        Assert.Throws<ArgumentOutOfRangeException>(() => OversampledSoftClip.Apply(quiet, 1f, 0.0, -0.01));
    }

    /// <summary>The clipper works in blocks; a signal that ends just after one, or starts a new one anywhere, must not show it.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(69)]
    [InlineData(1000)]
    public void TheSoftClip_GivesTheSameSamplesWhereverItsBlocksFall(int extra)
    {
        Random random = new(3);
        float[] whole = new float[OversampledSoftClip.BlockSamples + extra];
        for (int i = 0; i < whole.Length; i++) whole[i] = (float)(random.NextDouble() * 2 - 1);
        const int offset = 5000;
        float[] moved = [.. whole[offset..]];
        OversampledSoftClip.Apply(whole, 1.5f, -2.0, -0.01);
        OversampledSoftClip.Apply(moved, 1.5f, -2.0, -0.01);
        // The first samples of the shorter signal lack their neighbours; everything after the filters' reach is the same.
        Assert.Equal(whole[(offset + 70)..], moved[70..]);
    }

    private static float[] Sine(double level) =>
        [.. Enumerable.Range(0, 96_000).Select(i => (float)(level * Math.Sin(2 * Math.PI * 997 * i / 48_000)))];
}
