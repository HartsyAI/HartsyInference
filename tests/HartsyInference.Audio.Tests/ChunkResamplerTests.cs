using HartsyInference.Audio.Io;
using HartsyInference.Audio.Streaming;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class ChunkResamplerTests
{
    [Theory]
    [InlineData(48000, 16000, 1920)]
    [InlineData(44100, 24000, 44017)]
    [InlineData(24000, 16000, 79)]
    [InlineData(16000, 48000, 16381)]
    [InlineData(22050, 24000, 0)]
    public void ChunkBoundariesDoNotChangeTheSignal(int source, int target, int length)
    {
        float[] input = new float[length];
        for (int i = 0; i < length; i++) input[i] = MathF.Sin(0.17f * i);
        float[] expected = Resampler.Create(source, target).Resample(input);
        ChunkResampler converter = new(source, target);
        List<float> actual = [];
        for (int i = 0; i < length; i += 317)
            actual.AddRange(converter.Push(input.AsSpan(i, Math.Min(317, length - i))));
        actual.AddRange(converter.Complete());
        Assert.Empty(converter.Complete());
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0, 0.00001f);
    }

    [Fact]
    public void PathologicalInputRatesFailBeforeAllocation()
    {
        Assert.Throws<ArgumentException>(() => new ChunkResampler(16001, 16000));
    }
}
