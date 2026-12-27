using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class Qwen4CastPolicyTests
{
    private const long GiB = 1L << 30;

    private static TextPlacement Resident => new(TextPlacementMode.Gpu, true, ["cuda:1"], 0, 6 * GiB, 16 * GiB, "resident")
    {
        DeviceBudgets = [new("cuda:1", 6 * GiB, 16 * GiB, TextPlacementPlanner.ReserveBytes)],
        Qwen4PrefillBytes = GiB,
    };

    private static TextPlacement Split => Resident with
    {
        Mode = TextPlacementMode.Split, Devices = ["cuda:1", "cuda:3"], RequiredBytes = 13 * GiB,
        Qwen4Stages = new([new("cuda:1", 0, 3), new("cuda:3", 3, 4)],
            [false, false], [0, 0], [GiB, GiB, GiB, GiB], [GiB, GiB, GiB, GiB], 0),
        DeviceBudgets =
        [
            new("cuda:1", 6 * GiB, 16 * GiB, TextService.Qwen4PlanSlackBytes),
            new("cuda:3", 7 * GiB, 16 * GiB, TextService.Qwen4PlanSlackBytes),
        ],
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PackedForecastCannotRetainUnpricedCastsUnderALimitOrReserve(bool split)
    {
        TextPlacement source = split ? Split : Resident;
        Assert.Null(Qwen4StagePlacement.WithCastPolicy(source, new(), null).CacheWeightCasts);
        Assert.True(Qwen4StagePlacement.WithCastPolicy(source, new(), true).CacheWeightCasts);
        Assert.False(Qwen4StagePlacement.WithCastPolicy(source, new(), false).CacheWeightCasts);
        MemoryPolicy[] constrained = [new() { VramLimit = "8 GiB" }, new() { VramReserve = "512 MiB" }];
        foreach (MemoryPolicy policy in constrained)
        {
            TextPlacement automatic = Qwen4StagePlacement.WithCastPolicy(source, policy, null);
            Assert.True(automatic.Feasible);
            Assert.False(automatic.CacheWeightCasts);
            TextPlacement forced = Qwen4StagePlacement.WithCastPolicy(source, policy, true);
            Assert.False(forced.Feasible);
            Assert.Contains("CacheWeightCasts", forced.Reason);
        }
    }

    [Fact]
    public void AForcedCacheCannotBeSilentlyDisabledByTheOffloadExecutor()
    {
        TextPlacement single = Resident with { Mode = TextPlacementMode.Offload, CpuExperts = true };
        TextPlacement mixed = Split with { CpuExperts = true, Qwen4Stages = Split.Qwen4Stages! with { Offloaded = [true, false] } };
        Assert.False(Qwen4StagePlacement.WithCastPolicy(single, new(), true).Feasible);
        Assert.Null(TextService.Qwen4OffloadRetry(new() { Messages = [], Placement = "auto", CacheWeightCasts = true },
            new(), new OutOfVramException("upload")));
        Assert.False(Qwen4StagePlacement.WithCastPolicy(mixed, new(), true).Feasible);
        Assert.False(Qwen4StagePlacement.WithCastPolicy(single, new(), null).CacheWeightCasts);
        Assert.Null(Qwen4StagePlacement.WithCastPolicy(mixed, new(), null).CacheWeightCasts);
        Assert.False(Qwen4StagePlacement.WithCastPolicy(mixed, new() { VramLimit = "8 GiB" }, null).CacheWeightCasts);
    }

    [Fact]
    public void WarmCastsAreChargedToTheirOwnStageOnceWithoutReclaimingOrReservingThem()
    {
        TextPlacement loaded = Split;
        MemoryPolicy policy = new() { VramLimit = "8 GiB" };
        TextPlacement refused = TextService.PriceQwen4Casts(loaded, policy, null, i => i == 0 ? 0 : GiB + 1);
        Assert.False(refused.Feasible);
        Assert.Contains("cuda:3", refused.Reason);
        TextPlacement reuse = TextService.PriceQwen4Casts(loaded, policy, null, i => i == 0 ? 2 * GiB : GiB);
        Assert.True(reuse.Feasible);
        Assert.False(reuse.CacheWeightCasts);
        Assert.Null(loaded.CacheWeightCasts);
        Assert.Equal(2 * GiB, reuse.DeviceBudgets![0].WeightCastBytes);
        Assert.Equal(GiB, reuse.DeviceBudgets[1].WeightCastBytes);
        Assert.Equal(16 * GiB, reuse.RequiredBytes);
        Assert.Same(reuse, TextService.PriceQwen4Casts(reuse, policy, null, _ => throw new InvalidOperationException()));
        TextService.Qwen4StageUsage stage = new(0, 0, 0, 4 * GiB);
        TextPlacement run = TextService.ForecastQwen4Run(reuse, [stage, stage], 0, 2 * GiB);
        Assert.True(run.Feasible);
        Assert.Equal(2 * GiB, run.CommitBytes);
        Assert.Equal(2 * (GiB + TextService.Qwen4PlanSlackBytes), run.RequiredBytes);
    }

    [Fact]
    public void WarmRepricingRespectsForcedRetentionMissingTelemetryAndExtraReserve()
    {
        MemoryPolicy cap = new() { VramLimit = "8 GiB", VramReserve = "2 GiB" };
        TextPlacement held = Resident with { CacheWeightCasts = true };
        Assert.False(TextService.PriceQwen4Casts(held, cap, null, _ => 0).Feasible);
        Assert.False(TextService.PriceQwen4Casts(Resident, cap, true, _ => 0).Feasible);
        TextPlacement unknown = TextService.PriceQwen4Casts(Resident, cap, null, _ => -1);
        Assert.False(unknown.Feasible);
        Assert.True(unknown.TelemetryMissing);
        long room = TextPlacementPlanner.ReserveBytes;
        Assert.True(TextService.PriceQwen4Casts(Resident, cap, null, _ => room).Feasible);
        Assert.False(TextService.PriceQwen4Casts(Resident, cap, null, _ => room + 1).Feasible);
    }
}
