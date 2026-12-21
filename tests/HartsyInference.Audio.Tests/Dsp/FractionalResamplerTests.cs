using HartsyInference.Audio.Io;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>Reading between the samples of a tone gives the tone.</summary>
public sealed class FractionalResamplerTests
{
    [Theory]
    [InlineData(440.0, 0.9996)]
    [InlineData(19000.0, 0.9996)]
    [InlineData(19000.0, 1.0003)]
    [InlineData(5000.0, 0.731)]
    public void ATone_IsReadAtAnyStep(double frequency, double step)
    {
        const int rate = 44100;
        float[] tone = [.. Enumerable.Range(0, rate).Select(i => (float)Math.Sin(2 * Math.PI * frequency * i / rate))];
        float[] read = FractionalResampler.Read(tone, step, (int)(tone.Length / step));
        double worst = 0;
        for (int i = 100; i < read.Length - 200; i++)
            worst = Math.Max(worst, Math.Abs(read[i] - Math.Sin(2 * Math.PI * frequency * i * step / rate)));
        Assert.True(worst < 2e-3, $"off by {worst:e1}");
    }

    [Fact]
    public void AStepOfOne_GivesTheSamples()
    {
        Random random = new(1);
        float[] noise = [.. Enumerable.Range(0, 5000).Select(_ => (float)random.NextDouble())];
        float[] read = FractionalResampler.Read(noise, 1, noise.Length);
        for (int i = 0; i < noise.Length; i++) Assert.Equal(noise[i], read[i], 1e-6f);
    }
}
