using HartsyInference.Engine.Placement;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class ByteWeightedSplitPlannerTests
{
    private const long GiB = 1L << 30;

    /// <summary>Ergo's shape: a 1.4 GB first layer, 63 layers of 9.7 GB, a 4.3 GB head on the last stage.</summary>
    private static long[] ErgoLayers() => [.. new[] { (long)(1.38 * GiB) }.Concat(Enumerable.Repeat((long)(9.04 * GiB), 63))];

    private const long ErgoHead = (long)(4.0 * GiB);

    [Fact]
    public void ErgoOverFiveBigCards_Fits_AndTheSmallFirstLayerPullsMoreLayersOntoStageZero()
    {
        string[] devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3", "cuda:4"];
        long[] free = [.. Enumerable.Repeat(140 * GiB, 5)];

        SplitPlan plan = ByteWeightedSplitPlanner.Plan(devices, free, ErgoLayers(), ErgoHead, reserveBytes: 4 * GiB);

        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(0, plan.Stages[0].StartLayer);
        Assert.Equal(64, plan.Stages[^1].EndLayer);
        for (int i = 1; i < plan.Stages.Count; i++) Assert.Equal(plan.Stages[i - 1].EndLayer, plan.Stages[i].StartLayer);
        Assert.All(plan.Stages, static s => Assert.True(s.Fits));
        // The head lives on the last stage, so it gets the fewest layers.
        Assert.True(plan.Stages[^1].EndLayer - plan.Stages[^1].StartLayer <= plan.Stages[0].EndLayer - plan.Stages[0].StartLayer);
    }

    [Fact]
    public void ErgoOverFourEightyGigabyteCards_IsRefusedByName_WithTheDeviceThatCannotHoldItsShare()
    {
        string[] devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"];
        long[] free = [.. Enumerable.Repeat(80 * GiB, 4)];

        SplitPlan plan = ByteWeightedSplitPlanner.Plan(devices, free, ErgoLayers(), ErgoHead, reserveBytes: 2 * GiB);

        Assert.False(plan.Feasible);
        Assert.Contains("cuda:", plan.Reason, StringComparison.Ordinal);
        Assert.Contains("needs", plan.Reason, StringComparison.Ordinal);
        Assert.Contains(plan.Stages, static s => !s.Fits);
    }

    [Fact]
    public void ALargeLaterStage_IsNotUnderestimatedByAnAverage()
    {
        // 1 GB first layer and four 10 GB layers on two 30 GB devices: an average (10.2 GB a layer, 2.5 layers each) would put the cut in the middle.
        long[] layers = [1 * GiB, 10 * GiB, 10 * GiB, 10 * GiB, 10 * GiB];

        SplitPlan plan = ByteWeightedSplitPlanner.Plan(["a", "b"], [31 * GiB, 31 * GiB], layers, 0, reserveBytes: 1 * GiB);

        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(21 * GiB, plan.Stages[0].RequiredBytes);   // layers 0..2
        Assert.Equal(20 * GiB, plan.Stages[1].RequiredBytes);
    }

    [Fact]
    public void ExplicitRatiosThatDoNotFit_AreRefused_NeverPlacedAnyway()
    {
        long[] layers = [.. Enumerable.Repeat(10 * GiB, 8)];

        SplitPlan plan = ByteWeightedSplitPlanner.Plan(["small", "big"], [21 * GiB, 200 * GiB], layers, 0, reserveBytes: 1 * GiB, ratios: [1f, 1f]);

        Assert.False(plan.Feasible);
        Assert.Contains("small", plan.Reason, StringComparison.Ordinal);
        Assert.Equal(4, plan.Stages[0].EndLayer);
    }

    [Fact]
    public void ExplicitRatiosThatFit_AreHonoured()
    {
        long[] layers = [.. Enumerable.Repeat(10 * GiB, 8)];

        SplitPlan plan = ByteWeightedSplitPlanner.Plan(["a", "b"], [200 * GiB, 200 * GiB], layers, 0, reserveBytes: 1 * GiB, ratios: [3f, 1f]);

        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(6, plan.Stages[0].EndLayer);
    }

    [Fact]
    public void RuntimeBytesPerLayer_AreChargedToEveryLayer()
    {
        long[] layers = [.. Enumerable.Repeat(10 * GiB, 4)];

        SplitPlan without = ByteWeightedSplitPlanner.Plan(["a"], [45 * GiB], layers, 0, reserveBytes: 1 * GiB);
        SplitPlan with = ByteWeightedSplitPlanner.Plan(["a"], [45 * GiB], layers, 0, reserveBytes: 1 * GiB, runtimeBytesPerLayer: 2 * GiB);

        Assert.True(without.Feasible);
        Assert.False(with.Feasible);
        Assert.Equal(48 * GiB, with.Stages[0].RequiredBytes);
    }

    [Fact]
    public void TheHead_IsChargedToTheLastStageOnly()
    {
        long[] layers = [.. Enumerable.Repeat(10 * GiB, 4)];

        SplitPlan plan = ByteWeightedSplitPlanner.Plan(["a", "b"], [100 * GiB, 100 * GiB], layers, 8 * GiB, reserveBytes: 0);

        Assert.Equal(plan.Stages[0].EndLayer * 10 * GiB, plan.Stages[0].RequiredBytes);
        Assert.Equal((4 - plan.Stages[1].StartLayer) * 10 * GiB + 8 * GiB, plan.Stages[1].RequiredBytes);
    }

    [Fact]
    public void ADeviceWithNothingFree_GetsNoLayersThatFit_AndTheShortfallIsReported()
    {
        SplitPlan plan = ByteWeightedSplitPlanner.Plan(["a", "empty"], [100 * GiB, 0], [10 * GiB, 10 * GiB, 10 * GiB], 0, reserveBytes: 0);

        Assert.False(plan.Feasible);
        Assert.Contains("empty", plan.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void InvalidArguments_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => ByteWeightedSplitPlanner.Plan([], [], [1L], 0, 0));
        Assert.Throws<ArgumentException>(() => ByteWeightedSplitPlanner.Plan(["a", "b"], [1L, 1L], [1L], 0, 0));
        Assert.Throws<ArgumentException>(() => ByteWeightedSplitPlanner.Plan(["a"], [1L, 2L], [1L], 0, 0));
        Assert.Throws<ArgumentException>(() => ByteWeightedSplitPlanner.Plan(["a", "b"], [1L, 1L], [1L, 1L], 0, 0, ratios: [1f]));
    }
}
