using HartsyInference.Audio.Dsp;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class WaveCrossFadeTests
{
    [Fact]
    public void FadeOutTail_ClampsToBufferAndMutatesInPlace()
    {
        float[] pcm = [1f, 1f, 1f];

        float[] result = WaveCrossFade.FadeOutTail(pcm, 1000, 20f);

        Assert.Same(pcm, result);
        Assert.Equal(1f, result[0]);
        Assert.Equal(0.5f, result[1], 6);
        Assert.Equal(0f, result[2]);
    }

    [Fact]
    public void FadeOutTail_LeavesPrefixAndShortFadesUnchanged()
    {
        float[] pcm = [1f, 1f, 1f, 1f];
        WaveCrossFade.FadeOutTail(pcm, 1000, 1f);
        Assert.Equal(new float[] { 1f, 1f, 1f, 1f }, pcm);

        WaveCrossFade.FadeOutTail(pcm, 1000, 2f);
        Assert.Equal(new float[] { 1f, 1f, 1f, 0f }, pcm);
    }
}
