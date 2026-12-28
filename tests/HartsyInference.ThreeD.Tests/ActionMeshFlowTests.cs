using HartsyInference.ThreeD.Models.ActionMeshV2;

namespace HartsyInference.ThreeD.Tests;

public sealed class ActionMeshFlowTests
{
    [Fact]
    public void PinsOverlapAtTheCurrentNoiseLevelAndAppliesVideoGuidance()
    {
        float[] noise = new float[27];
        noise.AsSpan(9, 9).Fill(2f);
        noise.AsSpan(18).Fill(3f);
        float[] pinned = new float[18];
        pinned.AsSpan(0, 9).Fill(4f);
        pinned.AsSpan(9).Fill(6f);
        float[] output = new float[27];
        int call = 0;
        ActionMeshFlow.Sample(output, noise, pinned, 1, 2, 2, 3d, 1.4f, (poses, times, uncond, cond) =>
        {
            Assert.Equal(0f, times[0]);
            Assert.Equal(4f, poses[0]);
            Assert.Equal(call == 0 ? 1000f : 750f, times[1]);
            Assert.Equal(times[1], times[2]);
            Assert.Equal(call == 0 ? 2f : 3f, poses[9]);
            Assert.Equal(call == 0 ? 3f : 4.2f, poses[18], 5);
            uncond.Fill(2f);
            cond.Fill(4f);
            ++call;
        });

        Assert.Equal(2, call);
        Assert.Equal(pinned, output[..18]);
        Assert.All(output[18..], value => Assert.Equal(7.8f, value, 5));
    }

    [Fact]
    public void CancelsAfterTheCurrentModelCall()
    {
        using CancellationTokenSource source = new();
        Assert.Throws<OperationCanceledException>(() => ActionMeshFlow.Sample(new float[18], new float[18], new float[9],
            1, 1, 2, 3d, 1.4f, (_, _, _, _) => source.Cancel(), source.Token));
    }
}
