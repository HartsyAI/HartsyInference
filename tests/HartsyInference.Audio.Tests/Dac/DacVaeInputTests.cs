using HartsyInference.Audio.Dsp.Loudness;
using HartsyInference.Audio.Models.Codecs.Dac;
using Xunit;

namespace HartsyInference.Audio.Tests.Dac;

/// <summary>The loudness step in front of the DACVAE encoder (audiotools' <c>normalize</c> then <c>ensure_max_of_audio</c>, as Irodori-TTS applies them).</summary>
public sealed class DacVaeInputTests
{
    private const int Rate = 48_000;

    [Fact]
    public void NormalizeLoudness_MovesAClipToTheTarget_InTheAudiotoolsMeter()
    {
        float[] clip = TinyDacWeights.Wave(Rate * 3 + 1_234);
        DacVae.NormalizeLoudness(clip, Rate, -16.0);
        Assert.True(clip.Max(MathF.Abs) <= 1f);
        Assert.Equal(-16.0, Bs1770Loudness.Integrated(clip, Rate, zeroPaddedTailBlock: true), 1e-3);
    }

    [Fact]
    public void NormalizeLoudness_ScalesDownAPeakThatPassesOne_AfterTheGain()
    {
        // A quiet tone with one loud click: the gain that brings the tone to -16 LUFS pushes the click past full scale.
        float[] clip = new float[Rate * 2];
        for (int i = 0; i < clip.Length; i++) clip[i] = 0.01f * MathF.Sin(i * 0.05f);
        clip[Rate] = 0.9f;
        float[] boosted = [.. clip];
        double measured = Bs1770Loudness.Integrated(boosted, Rate, zeroPaddedTailBlock: true);
        Bs1770Loudness.ApplyGain(boosted, measured, -16.0);
        Assert.True(boosted.Max(MathF.Abs) > 1f, "the case must need the peak step");

        DacVae.NormalizeLoudness(clip, Rate, -16.0);
        Assert.Equal(1f, clip.Max(MathF.Abs), 1e-6);
        // The same shape as the boosted clip, only scaled down by its peak.
        float peak = boosted.Max(MathF.Abs);
        for (int i = 0; i < clip.Length; i += 997)
            Assert.Equal(boosted[i] / peak, clip[i], 1e-6);
    }

    [Fact]
    public void NormalizeLoudness_LeavesSilenceSilent()
    {
        float[] clip = new float[Rate];
        DacVae.NormalizeLoudness(clip, Rate, -16.0);
        Assert.All(clip, v => Assert.Equal(0f, v));
    }
}
