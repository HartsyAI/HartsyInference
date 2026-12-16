using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The one place a fast tick source is thinned for the SSE route and the CLI. The clock is injected, so nothing sleeps.</summary>
public sealed class ThrottledProgressTests
{
    private long _now;

    private (ThrottledProgress Throttle, StagedProgressTests.Collect Sink) Make()
    {
        StagedProgressTests.Collect sink = new();
        return (new ThrottledProgress(sink, intervalMs: 100, nowMs: () => _now), sink);
    }

    private static StepPreview Tick(string stage, int step, int total) => new() { Stage = stage, Step = step, TotalSteps = total };

    [Fact]
    public void ThousandsOfTicksInOneInstantKeepTheFirstAndTheLastOfAStage()
    {
        (ThrottledProgress throttle, StagedProgressTests.Collect sink) = Make();

        for (int i = 1; i <= 5000; i++)
            throttle.Report(Tick("semantic", i, 5000));

        Assert.Equal([1, 5000], sink.Ticks.Select(t => t.Step));
    }

    [Fact]
    public void TicksAreLetThroughAtMostOncePerInterval()
    {
        (ThrottledProgress throttle, StagedProgressTests.Collect sink) = Make();

        for (int i = 1; i <= 100; i++)
        {
            _now = i * 10;
            throttle.Report(Tick("semantic", i, 100000));
        }

        Assert.InRange(sink.Ticks.Count, 9, 11);
    }

    [Fact]
    public void AStageThatStopsEarlyStillEndsOnItsLastTickWhenTheNextStageStarts()
    {
        (ThrottledProgress throttle, StagedProgressTests.Collect sink) = Make();

        for (int i = 1; i <= 50; i++)
            throttle.Report(Tick("semantic", i, 4000));
        throttle.Report(Tick("acoustic", 1, 32));

        Assert.Equal([("semantic", 1), ("semantic", 50), ("acoustic", 1)], sink.Ticks.Select(t => (t.Stage!, t.Step)));
    }

    [Fact]
    public void FlushReleasesTheTickHeldBack()
    {
        (ThrottledProgress throttle, StagedProgressTests.Collect sink) = Make();
        throttle.Report(Tick("a", 1, 10));
        throttle.Report(Tick("a", 2, 10));

        throttle.Flush();
        throttle.Flush();

        Assert.Equal([1, 2], sink.Ticks.Select(t => t.Step));
    }

    [Fact]
    public void ATickAtOnePassesAndSupersedesTheOneHeld()
    {
        (ThrottledProgress throttle, StagedProgressTests.Collect sink) = Make();
        throttle.Report(Tick("a", 1, 0));
        throttle.Report(Tick("a", 2, 0));

        throttle.Report(new StepPreview { Stage = "a", Step = 1, TotalSteps = 0, OverallFraction = 1f });

        Assert.Equal(2, sink.Ticks.Count);
        Assert.Equal(1f, sink.Ticks[^1].OverallFraction);
    }
}
