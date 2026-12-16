using HartsyInference.Audio.Sampling;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>The windowed penalty YuE2 and ACE Music V1 Flash share, against values worked out by hand from the rule YuE2 had of its own: <c>alpha = penalty^count</c> over the last
/// <c>window</c> ids, a negative logit times alpha, any other divided by it, a masked one left alone.</summary>
public sealed class RepetitionPenaltyWindowTests
{
    [Fact]
    public void ApplyWindow_KeepsYue2sRule()
    {
        float[] scores = [3f, -2f, 0f, 4f, float.NegativeInfinity, 1f, -8f];
        // The window is the last eight ids: 101 twice, 100 once, 103 three times, 104 once and 99 once, which is below the first score. 105 and 106 are older than the window.
        int[] history = [105, 106, 106, 101, 100, 103, 104, 103, 99, 101, 103];
        RepetitionPenalty.ApplyWindow(scores, history, window: 8, penalty: 2f, baseId: 100);
        Assert.Equal([1.5f, -8f, 0f, 0.5f, float.NegativeInfinity, 1f, -8f], scores);

        float[] released = [3f, -2f, 1f];
        RepetitionPenalty.ApplyWindow(released, [0, 1, 1, 0, 1], window: 100, penalty: 1.2f, baseId: 0);
        Assert.Equal(3f / 1.44f, released[0], 1e-6f);
        Assert.Equal(-2f * 1.728f, released[1], 1e-6f);
        Assert.Equal(1f, released[2]);

        float[] untouched = [3f, -2f];
        RepetitionPenalty.ApplyWindow(untouched, [0, 1], window: 100, penalty: 1f, baseId: 0);
        RepetitionPenalty.ApplyWindow(untouched, [], window: 100, penalty: 2f, baseId: 0);
        Assert.Equal([3f, -2f], untouched);
    }
}
