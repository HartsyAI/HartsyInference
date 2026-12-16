using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The stage arithmetic every music family reports through: a fraction that never moves backwards and ends at 1.0.</summary>
public sealed class StagedProgressTests
{
    internal sealed class Collect : IProgress<StepPreview>
    {
        public List<StepPreview> Ticks { get; } = [];

        public void Report(StepPreview value) => Ticks.Add(value);
    }

    /// <summary>Plays a run through <paramref name="stages"/>: each stage reports <paramref name="reportedFraction"/> of its budget (1 = all of it), with a known total or none.</summary>
    internal static List<StepPreview> Play(IReadOnlyList<(string Name, double Weight)> stages, double reportedFraction, bool knownTotal)
    {
        Collect sink = new();
        StagedProgress progress = new(stages, sink);
        foreach ((string name, _) in stages)
        {
            int reported = (int)(200 * reportedFraction);
            for (int done = 1; done <= reported; done++)
                progress.Report(name, done, knownTotal ? 200 : 0);
        }
        progress.Complete();
        return sink.Ticks;
    }

    internal static void AssertWellFormed(IReadOnlyList<(string Name, double Weight)> stages, List<StepPreview> ticks)
    {
        Assert.NotEmpty(ticks);
        float previous = 0;
        int previousStage = 0;
        foreach (StepPreview tick in ticks)
        {
            Assert.NotNull(tick.OverallFraction);
            Assert.True(tick.OverallFraction >= previous, $"{tick.Stage} {tick.Step}: {tick.OverallFraction} after {previous}");
            Assert.InRange(tick.OverallFraction!.Value, 0f, 1f);
            Assert.Equal(stages.Count, tick.StageCount);
            Assert.True(tick.StageIndex >= previousStage);
            Assert.Equal(stages[tick.StageIndex - 1].Name, tick.Stage);
            previous = tick.OverallFraction.Value;
            previousStage = tick.StageIndex;
        }
        Assert.Equal(1f, ticks[^1].OverallFraction);
    }

    [Theory]
    [InlineData(1.0, true)]
    [InlineData(0.3, true)]
    [InlineData(1.0, false)]
    [InlineData(0.3, false)]
    public void TheFractionNeverMovesBackAndEndsAtOne(double reportedFraction, bool knownTotal)
    {
        (string, double)[] stages = [("score", 10), ("semantic", 45), ("acoustic", 40), ("decode", 5)];

        AssertWellFormed(stages, Play(stages, reportedFraction, knownTotal));
    }

    [Fact]
    public void AStageThatStopsEarlyIsFollowedByAJumpForward()
    {
        (string, double)[] stages = [("tokens", 1), ("decode", 1)];
        Collect sink = new();
        StagedProgress progress = new(stages, sink);

        progress.Report("tokens", 10, 1000);
        float stopped = sink.Ticks[^1].OverallFraction!.Value;
        progress.Report("decode", 1, 4);

        Assert.True(stopped < 0.01f);
        Assert.True(sink.Ticks[^1].OverallFraction >= 0.5f);
    }

    [Fact]
    public void ATickBelowTheHighestSoFarIsHeldAtIt()
    {
        (string, double)[] stages = [("a", 1), ("b", 1)];
        Collect sink = new();
        StagedProgress progress = new(stages, sink);

        progress.Report("b", 5, 10);
        progress.Report("a", 1, 10);

        Assert.Equal(sink.Ticks[0].OverallFraction, sink.Ticks[1].OverallFraction);
    }

    [Fact]
    public void AnUnknownTotalCountsUpWithoutDividingByZeroOrFinishingTheStage()
    {
        (string, double)[] stages = [("tokens", 1), ("decode", 1)];
        Collect sink = new();
        StagedProgress progress = new(stages, sink);

        for (int done = 1; done <= 100000; done *= 10)
            progress.Report("tokens", done, 0);

        Assert.Equal([1, 10, 100, 1000, 10000, 100000], sink.Ticks.Select(t => t.Step));
        Assert.All(sink.Ticks, t => Assert.True(t.OverallFraction is >= 0f and < 0.5f));
    }

    [Fact]
    public void ATickOutsideTheTableKeepsItsStepsAndHasNoFraction()
    {
        Collect sink = new();
        StagedProgress progress = new([("a", 1)], sink);

        progress.Report("other", 3, 9);

        Assert.Equal((3, 9, null), (sink.Ticks[0].Step, sink.Ticks[0].TotalSteps, sink.Ticks[0].OverallFraction));
    }

    [Fact]
    public void WithoutASinkNothingIsReportedAndNothingThrows()
    {
        StagedProgress progress = new([("a", 1)], null);

        progress.Report("a", 1, 2);
        progress.Complete();
    }
}
