using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class GenericExpertPrefetchTests
{
    private const long GiB = 1L << 30;
    private static readonly MemoryPolicy Required = new() { Prefetch = "on", ExpertCacheVram = "1GiB" };

    [Fact]
    public void RoomyCudaRequiresTheSameCpuMissCacheAsForcedOffload()
    {
        TextPlacementDemand demand = GenericMoe(DType.Q8_0);
        Assert.True(demand.ExpertsHostRunnable);
        Assert.True(demand.ExpertBytes > GiB);
        TextPlacement auto = Plan(demand, Required);
        TextPlacement forced = Plan(demand, Required, TextPlacementMode.Offload);
        Assert.True(auto.Feasible, auto.Reason);
        Assert.Equal(TextPlacementMode.Offload, auto.Mode);
        Assert.True(auto.CpuExperts);
        Assert.Equal(GiB, auto.ExpertBudgetBytes);
        Assert.Equal(forced.RequiredBytes, auto.RequiredBytes);
        Assert.Equal(forced.ExpertUploadBytes, auto.ExpertUploadBytes);
        Assert.Same(auto, ExpertOffloadSetup.CheckPrefetch(auto, Required, autoCandidate: true));
        TextService.ValidateReuse(auto, Required, new TextRequest { Messages = [], Memory = Required, Placement = "auto" });

        Assert.Equal(TextPlacementMode.Gpu, Plan(demand, Required with { Prefetch = "off" }).Mode);
        Assert.Equal(TextPlacementMode.Gpu, Plan(demand, Required with { Prefetch = null }).Mode);
        Assert.False(Plan(demand, Required with { ExpertCacheVram = "1MiB" }).Feasible);
    }

    [Fact]
    public void RequiredPrefetchCannotOverrideCpuOrDeviceRestrictions()
    {
        TextPlacementDemand demand = GenericMoe(DType.Q8_0);
        TextPlacementDemand unsupported = GenericMoe(DType.F32);
        Assert.False(unsupported.ExpertsHostRunnable);
        foreach (TextPlacement plan in new[]
        {
            Plan(demand, Required with { CpuCompute = "off" }),
            Plan(demand, Required with { CpuOffload = "off" }),
            Plan(demand, Required, TextPlacementMode.Gpu),
            Plan(demand, Required, casts: true),
            Plan(unsupported, Required),
            Plan(demand, Required, device: "vulkan:0"),
        })
        {
            Assert.Equal(TextPlacementMode.Gpu, plan.Mode);
            Assert.False(ExpertOffloadSetup.CheckPrefetch(plan, Required, autoCandidate: true).Feasible);
            Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(plan, Required));
        }
    }

    [Fact]
    public void GenericPrefetchDoesNotReplaceRequiredStagesOrSpecializedSplitCachePlanning()
    {
        TextPlacementDemand demand = GenericMoe(DType.Q8_0) with { WeightCasts = null };
        TextPlacement constrained = TextPlacementProbe.PlanSnapshot(demand with { RequireAllDevices = true }, null,
            [new("cuda:0", 32 * GiB), new("cuda:1", 32 * GiB)], TextPlacementMode.Auto, Required, 32 * GiB, null, 16);
        Assert.Equal(TextPlacementMode.Split, constrained.Mode);
        Assert.False(ExpertOffloadSetup.CheckPrefetch(constrained, Required, autoCandidate: true).Feasible);
        Assert.Equal(TextPlacementMode.Gpu, Plan(demand with { SplitExpertOffload = true }, Required).Mode);
    }

    private static TextPlacement Plan(TextPlacementDemand demand, MemoryPolicy policy,
        TextPlacementMode mode = TextPlacementMode.Auto, bool? casts = null, string device = "cuda:0") =>
        TextPlacementProbe.PlanSnapshot(demand, null, [new(device, 32 * GiB)], mode, policy, 32 * GiB, null, 16,
            cacheWeightCasts: casts);

    private static TextPlacementDemand GenericMoe(DType type)
    {
        List<TextTensorInfo> tensors = [];
        for (int layer = 0; layer < 4; layer++)
        {
            foreach (string projection in new[] { "gate", "up", "down" })
                tensors.Add(new($"blk.{layer}.ffn_{projection}_exps.weight", type, 64L * 2048 * 1024,
                    projection == "down" ? 1024 : 2048));
        }
        return TextPlacementDemandReader.FromHeader(tensors, key => key switch
        {
            "block_count" => 4,
            "expert_count" => 64,
            "expert_used_count" => 2,
            "embedding_length" => 2048,
            "expert_feed_forward_length" => 1024,
            "attention.head_count" => 16,
            _ => null,
        }, 8192, includeRedundantSplits: false, kvF16: true, architecture: "qwen3moe");
    }
}
