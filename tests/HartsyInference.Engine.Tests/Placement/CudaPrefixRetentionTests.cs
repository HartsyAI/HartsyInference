using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Model-free CUDA placement cases. Each layer holds 100 bytes of weights and 100 bytes of
/// cache, a shrink copies 80 bytes per layer, and prefill needs 100 bytes on each participating device.</summary>
public sealed class CudaPrefixRetentionTests
{
    private const long Reserve = TextPlacementPlanner.ReserveBytes;
    private static readonly TextPlacementDemand Work = new(400, 0, 4, 40, 10, 10)
    {
        LayerBytes = [100, 100, 100, 100],
        RetentionCopyBytes = 320,
    };

    [Fact]
    public void OneGpuPaysTheHigherPhase()
    {
        TextPlacement Plan(long room) => TextPlacementPlanner.Plan(Work, [new("cuda:0", Reserve + room)], null, TextPlacementMode.Gpu);
        Assert.True(Plan(1120).Feasible);
        Assert.False(Plan(1119).Feasible);
        Assert.Equal(900, (Work with { RetentionCopyBytes = 80 }).TotalBytes);
    }

    [Fact]
    public void ForcedUnequalCutChargesTheOwningStagesAndReconstructsWarmBytes()
    {
        TextPlacement Plan(long last) => TextPlacementPlanner.Plan(Work with { Ratios = [1f, 3f] },
            [new("cuda:0", Reserve + 300), new("cuda:1", Reserve + last)], null, TextPlacementMode.Split);
        TextPlacement fit = Plan(840);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(1, fit.Stages![0].EndLayer);
        Assert.Equal(Reserve + 300, fit.DeviceBudgets![0].RequiredBytes);
        Assert.Equal(Reserve + 840, fit.DeviceBudgets[1].RequiredBytes);
        TextPlacement shortfall = Plan(839);
        Assert.False(shortfall.Feasible);
        Assert.Contains("Prefix retention on cuda:1", shortfall.Reason);
        TransformerContext context = new(4096, 4, 10, 40, 10, 100) { PlannedRetentionCopyBytes = 320 };
        for (int i = 0; i < fit.Stages.Count; i++)
        {
            LlmStagePlan stage = fit.Stages[i];
            long fixedBytes = (stage.EndLayer - stage.StartLayer) * 100L + Reserve;
            long run = context.StageBytes(fit, i, context.PlannedRows, context.PlannedPrefill, context.PlannedRetentionCopyBytes);
            Assert.Equal(fixedBytes + run, fit.DeviceBudgets[i].RequiredBytes);
        }
        Assert.Equal(400, context.StageBytes(fit, 1, 10, 100)); // Warm request without retention.
    }

    [Fact]
    public void WarmRunRepricesRetentionAndChecksTheSimultaneousCommitPeak()
    {
        TextPlacement loaded = TextPlacementPlanner.Plan(Work with { Ratios = [1f, 3f] },
            [new("cuda:0", Reserve + 300), new("cuda:1", Reserve + 840)], null, TextPlacementMode.Split) with
        {
            Transformer = new TransformerContext(4096, 4, 10, 40, 10, 100) { PlannedRetentionCopyBytes = 320 },
        };
        TextRequest request = new() { Messages = [], RawTokenIds = new int[5], MaxTokens = 4, PrefixCacheKey = "saved" };
        TextPlacement Preview(long last, long commit, string? key = "saved") => TextService.ForecastTransformerRun(
            loaded, request with { PrefixCacheKey = key }, 5, 0, [Reserve + 150, Reserve + last], commit, prefixLimit: 320);
        // One layer on the first stage uses 100 KV + max(50 prefill, 80 retention). The other
        // three layers use 300 KV + max(50, 240). With no key, both use just the 50 prefill.
        Assert.True(Preview(350, 500, null).Feasible);
        Assert.False(Preview(540, 720).Feasible);
        TextPlacement Run(long last, long commit) => TextService.ForecastTransformerRun(loaded, request, 5, 0,
            [Reserve + 180, Reserve + last], commit, prefixLimit: 320);
        Assert.True(Run(540, 720).Feasible);
        Assert.Contains("Prefix retention on cuda:1", Run(539, 720).Reason);
        Assert.Contains("commit", Run(540, 719).Reason);
        // With 100 bytes of prefill per stage, one stage peaks at prefill and the other at retention.
        Assert.Equal(20, StageRetention.DisjointBytes(loaded, 4, 100, 320));
    }

    [Fact]
    public void AutomaticCutsMoveALayerInsteadOfRejectingTheSplit()
    {
        TextPlacementDevice[] devices = [new("cuda:0", Reserve + 820), new("cuda:1", Reserve + 560)];
        TextPlacement original = TextPlacementPlanner.Plan(Work with { RetentionCopyBytes = 0 }, devices, null, TextPlacementMode.Split);
        Assert.Equal(3, original.Stages![0].EndLayer);
        TextPlacement adjusted = TextPlacementPlanner.Plan(Work, devices, null, TextPlacementMode.Split);
        Assert.True(adjusted.Feasible, adjusted.Reason);
        Assert.Equal(2, adjusted.Stages![0].EndLayer);
        Assert.Equal(Reserve + 560, adjusted.DeviceBudgets![1].RequiredBytes);
    }

    [Fact]
    public void AutomaticSubsetSkipsAHeadDeviceThatCannotHoldItsRetainedLayers()
    {
        TextPlacementDevice[] devices =
        [
            new("cuda:0", Reserve + 300), new("cuda:1", Reserve + 700), new("cuda:2", Reserve + 840),
        ];
        TextPlacement adjusted = TextPlacementPlanner.Plan(Work, devices, null, TextPlacementMode.Auto);
        Assert.True(adjusted.Feasible, adjusted.Reason);
        Assert.Equal(TextPlacementMode.Split, adjusted.Mode);
        Assert.Equal(new[] { "cuda:0", "cuda:2" }, adjusted.Devices);
    }

    [Theory]
    [InlineData(100, 0)]
    [InlineData(320, 100)]
    public void OffloadChargesOnlyUploadBytesAboveTheSeparateCopyPeak(long upload, long excess)
    {
        const long cache = TextPlacementPlanner.MinExpertBudgetBytes;
        TextPlacementDemand demand = Work with { ExpertBytes = cache + 1024, Uploads = new ExpertUploads(upload) };
        long needed = Reserve + cache + 1120 + excess;
        TextPlacement Plan(long free) => TextPlacementPlanner.Plan(demand, [new("cuda:0", free)], null, TextPlacementMode.Offload);
        TextPlacement fit = Plan(needed);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(cache, fit.ExpertBudgetBytes);
        Assert.Equal(excess, fit.ExpertUploadBytes);
        Assert.Equal(needed, fit.RequiredBytes);
        Assert.False(Plan(needed - 1).Feasible);
    }
}
