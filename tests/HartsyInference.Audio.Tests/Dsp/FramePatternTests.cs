using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The measure finds a buzz of known level at its own period and nowhere else.</summary>
public sealed class FramePatternTests
{
    [Fact]
    public void ARepeatingFrame_IsFoundAtItsLevel_AndOnlyAtItsPeriod()
    {
        const int period = 480, frames = 600;
        Random random = new(5);
        float[] frame = [.. Enumerable.Range(0, period).Select(_ => (float)(random.NextDouble() - 0.5))], music = new float[period * frames], both = new float[period * frames];
        for (int i = 0; i < music.Length; i++)
        {
            music[i] = (float)(random.NextDouble() - 0.5);
            both[i] = music[i] + 0.1f * frame[i % period];
        }
        Assert.InRange(FramePattern.Level(both, period), -21.0, -19.0);
        Assert.True(FramePattern.Level(both, period + 7) < -25);
        Assert.True(FramePattern.Level(music, period) < -25);
    }
}
