using HartsyInference.Audio.Models.FishAtd;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class FishAtdMelStreamTests
{
    [Fact]
    public void SilenceUsesTheFixedFloorButMissingHistoryIsZero()
    {
        FishAtdMelStream stream = new();
        Assert.Equal(5360, stream.RequiredSamples);
        Assert.Throws<ArgumentException>(() => stream.Append(new float[5120]));
        ReadOnlySpan<float> window = stream.Append(new float[5360]);
        Assert.Equal(128 * 300, window.Length);
        for (int channel = 0; channel < 128; channel++)
        {
            Assert.Equal(0f, window[channel * 300 + 267]);
            Assert.Equal(-0.63960062f, window[channel * 300 + 268], 6);
            Assert.Equal(-0.63960062f, window[channel * 300 + 299], 6);
        }
        Assert.Equal(5120, stream.RequiredSamples);
        Assert.Throws<ArgumentException>(() => stream.Append(new float[5360]));
        stream.Reset();
        Assert.Equal(5360, stream.RequiredSamples);
    }

    [Fact]
    public void ContinuousStreamMatchesIndependentSpectrumAcrossOverlapAndEviction()
    {
        FishAtdMelStream stream = new();
        float[] audio = Signal();
        // NumPy double-precision rfft on 400 samples with periodic Hann, Slaney area normalization,
        // log10 power and the checkpoint's fixed floor. Frame 84 is the oldest frame after 12 steps.
        ReadOnlySpan<float> window = stream.Append(audio.AsSpan(0, 5360));
        Check(0.78312905f, window[268]);
        Check(1.2384279f, window[21 * 300 + 299]);
        window = stream.Append(audio.AsSpan(5360, 5120));
        Check(1.2384279f, window[21 * 300 + 267]);
        Check(0.90972535f, window[45 * 300 + 268]);
        Check(0.97568583f, window[77 * 300 + 299]);
        for (int block = 2; block < 12; block++)
        {
            window = stream.Append(audio.AsSpan(240 + block * 5120, 5120));
        }
        Check(0.81947618f, window[127 * 300]);
        Check(0.81432022f, window[98 * 300 + 130]);
        Check(0.59273897f, window[8 * 300 + 299]);
    }

    [Fact]
    public void CacheRolloverKeepsOnlyThePcmOverlap()
    {
        float[] audio = Signal();
        FishAtdMelStream stream = new();
        stream.Append(audio.AsSpan(0, 5360));
        ReadOnlySpan<float> rolled = stream.Append(audio.AsSpan(5360, 5120), resetContext: true);
        FishAtdMelStream fresh = new();
        Assert.True(fresh.Append(audio.AsSpan(5120, 5360)).SequenceEqual(rolled));
        stream.Reset();
        fresh.Reset();
        Assert.True(fresh.Append(audio.AsSpan(0, 5360)).SequenceEqual(stream.Append(audio.AsSpan(0, 5360))));
    }

    private static float[] Signal()
    {
        float[] samples = new float[12 * 5120 + 240];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = ((i * 73L + i * 13L * i) % 65521 - 32760) / 32768f;
        }
        return samples;
    }

    private static void Check(float expected, float actual) => Assert.InRange(MathF.Abs(expected - actual), 0f, 1e-4f);
}
