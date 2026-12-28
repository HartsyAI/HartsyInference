using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Lazy projections can outlive prefill. The device and commit ceilings must hold even when every cast is populated.</summary>
public sealed class WeightCastPlacementTests
{
    private const long MiB = 1L << 20;
    private const long GiB = 1L << 30;
    private const long Reserve = TextPlacementPlanner.ReserveBytes;
    private static readonly TextPlacementDemand Dense = new(2 * GiB, 0, 16, 0, 512)
    {
        LayerBytes = [.. Enumerable.Repeat(128 * MiB, 16)],
        WeightCasts = new WeightCastProfile([.. Enumerable.Repeat(116 * MiB, 16)], 501 * MiB, 501 * MiB),
    };

    private static TextPlacement Plan(long free, bool? cache = null, long? commit = null, long hostWeights = 0) =>
        TextPlacementProbe.PlanSnapshot(Dense, null, [new("cuda:0", free)], TextPlacementMode.Gpu, new MemoryPolicy(),
            16 * GiB, commit, 32, cacheWeightCasts: cache, expandedHost: hostWeights);

    [Fact]
    public void AutoCachesAllLlamaProjectionsOnlyIfDeviceAndCommitBothAllowIt()
    {
        const long copies = (1856 + 501) * MiB;
        const long full = 2 * GiB + Reserve + copies;
        TextPlacement cached = Plan(full, commit: full + GiB, hostWeights: GiB);
        Assert.True(cached.Feasible, cached.Reason);
        Assert.True(cached.CacheWeightCasts);
        Assert.Equal(full, cached.RequiredBytes);
        Assert.Equal(copies, Assert.Single(cached.DeviceBudgets!).WeightCastBytes);
        TextPlacement smaller = Plan(full - 1);
        Assert.True(smaller.Feasible, smaller.Reason);
        Assert.False(smaller.CacheWeightCasts);
        Assert.Equal(2 * GiB + Reserve, smaller.RequiredBytes);
        Assert.Contains("slower", smaller.Reason);
        Assert.False(Plan(full, commit: full + GiB - 1, hostWeights: GiB).CacheWeightCasts);
        Assert.False(Plan(full, cache: false).CacheWeightCasts);
        Assert.False(Plan(full - 1, cache: true).Feasible);
        Assert.False(Plan(2 * GiB + Reserve - 1).Feasible);
    }

    [Fact]
    public void UnevenSplitChargesLayersAndHeadToTheirOwningStages()
    {
        TextPlacementDemand demand = Dense with { Ratios = [1, 1] };
        TextPlacement Split(long last, bool? cache) => TextPlacementProbe.PlanSnapshot(demand, null,
            [new("cuda:1", 12 * GiB), new("cuda:3", last)], TextPlacementMode.Split, new MemoryPolicy(),
            32 * GiB, null, 16, cacheWeightCasts: cache);
        TextPlacement cached = Split(12 * GiB, true);
        Assert.True(cached.Feasible, cached.Reason);
        Assert.True(cached.CacheWeightCasts);
        TextDeviceBudget first = cached.DeviceBudgets![0], last = cached.DeviceBudgets[1];
        int cut = cached.Stages![0].EndLayer;
        Assert.Equal(116 * MiB * cut, first.WeightCastBytes);
        Assert.Equal(116 * MiB * (16 - cut) + 501 * MiB, last.WeightCastBytes);
        Assert.Equal(Dense.WeightCasts!.Total, first.WeightCastBytes + last.WeightCastBytes);
        TextPlacement smaller = Split(last.RequiredBytes - 1, null);
        Assert.True(smaller.Feasible, smaller.Reason);
        Assert.False(smaller.CacheWeightCasts);
        Assert.False(Split(last.RequiredBytes - 1, true).Feasible);
    }

    [Fact]
    public void OversizedTransientProjectionStillRequiresWorkspace()
    {
        TextPlacementDemand demand = Dense with { WeightCasts = new WeightCastProfile(new long[16], 3 * GiB, 3 * GiB) };
        TextPlacement Run(long free) => TextPlacementProbe.PlanSnapshot(demand, null, [new("cuda:0", free)],
            TextPlacementMode.Gpu, new MemoryPolicy(), 8 * GiB, null, 32, cacheWeightCasts: false);
        Assert.False(Run(5 * GiB - 1).Feasible);
        TextPlacement fit = Run(5 * GiB);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(3 * GiB - Reserve, fit.DeviceBudgets![0].ExtraCastWorkspaceBytes);
        TextPlacement warm = fit with { Transformer = new TransformerContext(8192, 16, 512, 0, 0, 0) };
        Assert.False(TextService.ForecastTransformerRun(warm, new TextRequest { Messages = [] }, 1, 0, [3 * GiB - 1], null).Feasible);
    }

    [Fact]
    public void WarmRunChargesOnlyMissingCastsButEnforcesWholeResidentCap()
    {
        TextPlacement loaded = Plan(16 * GiB, cache: true) with { Transformer = new TransformerContext(8192, 16, 512, 0, 0, 0) };
        TextRequest request = new() { Messages = [], MaxTokens = 8 };
        long all = Dense.WeightCasts!.Total;
        TextPlacement Run(long casts, long free, long commit, long extra = 0) =>
            TextService.ForecastTransformerRun(loaded, request with { Memory = new MemoryPolicy { VramLimit = "6GiB" } },
                8, 0, [free], commit, usage: [new DeviceMemoryUsage(free, 16 * GiB, 0, 0, 2 * GiB + casts + extra, 0)
                    { WeightCastBytes = casts }]);
        Assert.False(Run(0, Reserve, all).Feasible);
        Assert.False(Run(all - MiB, Reserve + MiB, MiB - 1).Feasible);
        Assert.True(Run(all - MiB, Reserve + MiB, MiB).Feasible);
        Assert.True(Run(all, Reserve, 0).Feasible);
        Assert.False(Run(all, Reserve, 0, GiB).Feasible);
        Assert.Throws<HartsyInferenceException>(() =>
            TextService.ValidateReuse(loaded, new MemoryPolicy(), request with { CacheWeightCasts = false }));
    }

    [Fact]
    public void WarmAutoCanStopNewCastsWithoutFreeingHeldCopiesOrMutatingThePreview()
    {
        TextPlacement loaded = Plan(16 * GiB) with { Transformer = new TransformerContext(8192, 16, 512, 0, 0, 0) };
        TextPlacement Run(long held, bool? force = null) => TextService.ForecastTransformerRun(loaded,
            new TextRequest { Messages = [], MaxTokens = 8, Memory = new MemoryPolicy { VramLimit = "4GiB" }, CacheWeightCasts = force },
            8, 0, [Reserve], 0, usage: [new DeviceMemoryUsage(Reserve, 16 * GiB, 0, 0, 2 * GiB + held, 0) { WeightCastBytes = held }]);
        TextPlacement fit = Run(512 * MiB);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.False(fit.CacheWeightCasts);
        Assert.True(loaded.CacheWeightCasts);
        Assert.Equal(512 * MiB, fit.DeviceBudgets![0].WeightCastBytes);
        Assert.Equal(Reserve, fit.RequiredBytes);
        Assert.False(Run(512 * MiB + 1).Feasible);
        Assert.False(Run(0, true).Feasible);
        Assert.Contains("on demand", fit.Reason);
    }

    [Fact]
    public void WarmHybridCanDeferOnlyTheOptionalGrowth()
    {
        HybridMemoryProfile facts = new(0, 0, 0, 0, 2 * GiB, 0, 0, 0, 0, 0) { WeightCasts = Dense.WeightCasts };
        TextPlacement loaded = TextPlacementProbe.PlanSnapshot(Dense, facts, [new("cuda:0", 12 * GiB)],
            TextPlacementMode.Gpu, new MemoryPolicy(), 12 * GiB, null, 1);
        TextPlacement Run(long held, bool? force = null) => TextService.ForecastHybridRun(loaded,
            new MemoryPolicy { VramLimit = "4GiB" }, 8, 8, 512, 8192, 512, false, true, false, 4 * GiB, 0, Reserve,
            castsHeld: held, cacheWeightCasts: force);
        MemoryPolicy policy = new() { VramLimit = "4GiB", RamLimit = "1GiB" };
        TextRequest generation = new() { Messages = [], RawTokenIds = [1], MaxTokens = 8, Memory = policy };
        // ValidateReuse is called first by both the preview and actual load dispatch.
        TextService.ValidateReuse(loaded, policy, generation);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy, new TextRequest { Messages = [] }));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy, generation with { Placement = "offload" }));
        Assert.True(Run(512 * MiB).Feasible);
        Assert.False(Run(512 * MiB).CacheWeightCasts);
        Assert.False(Run(512 * MiB + 1).Feasible);
        Assert.False(Run(0, true).Feasible);
    }

    [Fact]
    public void WarmHybridAdmissionIncludesUnallocatedWeightCache()
    {
        HybridMemoryProfile facts = new(0, 0, 0, 0, 2 * GiB, 0, 0, 0, 0, 0) { WeightCasts = Dense.WeightCasts };
        TextPlacement loaded = TextPlacementProbe.PlanSnapshot(Dense, facts, [new("cuda:0", 12 * GiB)],
            TextPlacementMode.Gpu, new MemoryPolicy(), 12 * GiB, null, 1, cacheWeightCasts: true);
        Assert.True(loaded.CacheWeightCasts);
        TextPlacement Run(long held) => TextService.ForecastHybridRun(loaded, new MemoryPolicy(), 8, 8, 512, 8192,
            512, false, true, false, 4 * GiB, MiB, Reserve + MiB, castsHeld: held);
        Assert.False(Run(0).Feasible);
        TextPlacement almost = Run(Dense.WeightCasts!.Total - MiB);
        Assert.True(almost.Feasible, almost.Reason);
        Assert.Equal(MiB, almost.CommitBytes);
        Assert.Equal(Reserve + MiB, almost.RequiredBytes);
    }
}
