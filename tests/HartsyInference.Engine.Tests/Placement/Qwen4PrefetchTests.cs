using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class Qwen4PrefetchTests
{
    private const long MiB = 1L << 20, GiB = 1L << 30;
    private static readonly TextPlacementDevice Primary = new("cuda:1", 32 * GiB) { TotalBytes = 32 * GiB };
    private static readonly MemoryPolicy Required = new() { Prefetch = "on" };

    [Theory]
    [InlineData(1_000_000_000, 0)]
    [InlineData(2, 1)]
    public void TrunkLayerCountIsBoundedByTheCompleteHeaderBeforeSizingCaches(int blocks, int draft)
    {
        string path = Path.GetTempFileName();
        try
        {
            using (Tensor projection = new(new TensorShape(32, 32), DType.F32))
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "qwen4exp");
                writer.SetMetadata("qwen4exp.block_count", blocks);
                writer.SetMetadata("qwen4exp.nextn_predict_layers", draft);
                writer.SetMetadata("qwen4exp.embedding_length", 32u);
                writer.SetMetadata("qwen4exp.attention.recurrent_layers", new[] { false, false });
                writer.AddTensor("blk.0.attn_k.weight", projection);
                writer.Flush();
            }
            TextPlacementDemand Read() => TextPlacementDemandReader.FromGguf(path, 8192, false, true);
            if (draft == 0)
                Assert.Contains("block_count", Assert.Throws<InvalidDataException>(() => Read()).Message);
            else
                Assert.Equal(1, Read().LayerCount);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void RequiredPrefetchOnRoomyCudaUsesTheSameBudgetAsExplicitOffload()
    {
        MemoryPolicy policy = Required with { ExpertCacheVram = "1GiB" };
        TextPlacement auto = Single(policy);
        TextPlacement forced = Single(policy, TextPlacementMode.Offload);
        Assert.True(auto.Feasible, auto.Reason);
        Assert.Equal("cuda:1", auto.DeviceKey);
        Assert.Equal(TextPlacementMode.Offload, auto.Mode);
        Assert.Equal(GiB, auto.ExpertBudgetBytes);
        Assert.Equal(forced.RequiredBytes, auto.RequiredBytes);
        Assert.True(auto.CpuExperts);
        Assert.False(auto.CacheWeightCasts);
        Assert.Same(auto, ExpertOffloadSetup.CheckPrefetch(auto, policy));
        TextService.ValidateReuse(auto, policy, new TextRequest { Messages = [], Placement = "auto" });
        Assert.Equal(TextPlacementMode.Gpu, Single(policy with { Prefetch = null }).Mode);
        Assert.Equal(TextPlacementMode.Gpu, Single(policy with { Prefetch = "off" }).Mode);
    }

    [Fact]
    public void RoundedAutomaticCacheReportsActualDeviceBytesAndAcceptsThatCapOnReuse()
    {
        TextPlacement automatic = Single(Required);
        MemoryPolicy limit = Required with { ExpertCacheVram = "1GiB" };
        TextPlacement capped = Single(limit);
        Assert.True(automatic.Feasible, automatic.Reason);
        Assert.Equal(GiB, automatic.ExpertBudgetBytes);
        Assert.Equal(TextService.Qwen4ExpertCacheBudget(1200 * MiB, -1), automatic.ExpertBudgetBytes);
        Assert.Equal(capped.RequiredBytes, automatic.RequiredBytes);
        Assert.Equal(automatic.RequiredBytes, Assert.Single(automatic.DeviceBudgets!).RequiredBytes);
        Assert.DoesNotContain("every expert", automatic.Reason);
        TextService.ValidateReuse(automatic, limit, new TextRequest { Messages = [], Placement = "auto" });

        TextPlacement fixedCache = Single(Required, fixedMb: 1100);
        Assert.Equal(1100 * MiB, fixedCache.ExpertBudgetBytes);
        Assert.Equal(76 * MiB, fixedCache.RequiredBytes - automatic.RequiredBytes);
        TextPlacement WithCopies(TextPlacement plan) => TextService.WithQwen4HostCopies(
            plan with { HostRequiredBytes = 0, HostAvailableBytes = GiB }, 1200 * MiB, Required, -1);
        Assert.Equal(176 * MiB, WithCopies(automatic).ExpertHostBudgetBytes);
        Assert.Equal(100 * MiB, WithCopies(fixedCache).ExpertHostBudgetBytes);
    }

    [Fact]
    public void RequiredPrefetchCannotEnableAnExcludedExecutor()
    {
        foreach (TextPlacement plan in new[]
        {
            Single(Required, TextPlacementMode.Gpu),
            Single(Required with { CpuOffload = "off" }),
            Single(Required with { CpuCompute = "off" }),
            Single(Required, cpuKernels: false),
            Single(Required, casts: true),
        })
        {
            Assert.Equal(TextPlacementMode.Gpu, plan.Mode);
            Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(plan, Required));
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void HostOnlyOrUndersizedFixedCacheCannotPromisePrefetchOnWarmReuse(int fixedMb)
    {
        TextPlacement plan = Single(new(), fixedMb: fixedMb);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(fixedMb * MiB, plan.ExpertBudgetBytes);
        Assert.Same(plan, ExpertOffloadSetup.CheckPrefetch(plan, new() { Prefetch = "off" }));
        Assert.False(ExpertOffloadSetup.CheckPrefetch(plan, Required, autoCandidate: true).Feasible);
        Assert.Throws<NotSupportedException>(() => TextService.ValidateReuse(plan, Required, new TextRequest { Messages = [] }));
        Assert.Same(plan, ExpertOffloadSetup.CheckPrefetch(plan, null));
    }

    [Fact]
    public void FixedBytesAreExactButAutomaticBudgetsRoundDownLikeTheLoader()
    {
        // Two experts per layer, 300 MiB each. Auto rounds 300 MiB down to 256 MiB.
        TextPlacement automatic = Single(Required with { ExpertCacheVram = "300MiB" });
        Assert.False(automatic.CanPrefetchExperts);
        Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(automatic, Required));
        TextPlacement exact = Single(Required, fixedMb: 300);
        Assert.True(exact.CanPrefetchExperts);
        Assert.Same(exact, ExpertOffloadSetup.CheckPrefetch(exact, Required));
    }

    [Fact]
    public void OnlyAnAttachedCacheThatFitsOneOfItsOwnExpertsCanPrefetch()
    {
        Qwen4StagePlacement stages = new([new("cuda:1", 0, 1), new("cuda:0", 1, 3)], [true, true],
            [5 * MiB, MiB], [0, 0, 0], [12 * MiB, 16 * MiB, 4 * MiB], 0);
        Assert.Same(stages, stages.PlanPrefetch(2, true, out bool tooSmall));
        Assert.False(tooSmall);
        Qwen4StagePlacement usable = stages with { ExpertBudgets = [0, 2 * MiB] };
        Assert.Same(usable, usable.PlanPrefetch(2, true, out bool prefetch));
        Assert.True(prefetch);
        Qwen4StagePlacement mixed = stages with { Offloaded = [true, false], ExpertBudgets = [0, 0] };
        Assert.Same(mixed, mixed.PlanPrefetch(2, false, out bool idle));
        Assert.False(idle);
        Qwen4StagePlacement planned = mixed.PlanPrefetch(2, true, out bool active);
        Assert.True(active);
        Assert.Equal(new[] { true, true }, planned.Offloaded);
        Assert.Equal(new[] { 0L, 20 * MiB }, planned.ExpertBudgets);
        Assert.Equal(new[] { true, false }, mixed.Offloaded);
    }

    [Fact]
    public void ExplicitSplitCanAttachACacheWithoutChangingDevicesOrChargingExpertsTwice()
    {
        string path = Path.GetTempFileName();
        try
        {
            using (Tensor projection = new(new TensorShape(2, 256, 256), DType.Q8_0))
            using (GgufWriter writer = new(path))
            {
                projection.AsSpan<byte>().Clear();
                writer.SetMetadata("general.architecture", "qwen4exp");
                writer.SetMetadata("qwen4exp.block_count", 2u);
                writer.SetMetadata("qwen4exp.attention.recurrent_layers", new[] { true, true });
                writer.SetMetadata("qwen4exp.ssm.conv_kernel", 4u);
                writer.SetMetadata("qwen4exp.ssm.inner_size", 256u);
                writer.SetMetadata("qwen4exp.ssm.state_size", 64u);
                writer.SetMetadata("qwen4exp.ssm.group_count", 4u);
                writer.SetMetadata("qwen4exp.ssm.time_step_rank", 4u);
                writer.SetMetadata("qwen4exp.expert_count", 2u);
                writer.SetMetadata("qwen4exp.embedding_length", 256u);
                writer.SetMetadata("qwen4exp.expert_feed_forward_length", 256u);
                for (int i = 0; i < 2; i++)
                    foreach (string name in new[] { "gate", "up", "down" })
                        writer.AddTensor($"blk.{i}.ffn_{name}_exps.weight", projection);
                writer.Flush();
            }
            using GgufLoader header = new();
            header.Load(path);
            TextPlacementDemand demand = TextPlacementDemandReader.FromProbe(header, 8192, false, true);
            Assert.True(demand.ExpertsHostRunnable, demand.ExpertsHostReason);
            Assert.True(TextService.Qwen4StateMarkBytes(header.Metadata) > 0);
            TextPlacement fallback = Single(new()) with { AssumedContext = true, MaxNewTokens = 257 };
            TextPlacement Select(MemoryPolicy policy) => Qwen4StagePlacement.Select(header, demand,
                [Primary, Primary with { Device = "cuda:0" }], policy, TextPlacementMode.Split, fallback);
            TextPlacement original = Select(new());
            Assert.True(original.Feasible, original.Reason);
            Assert.False(original.CpuExperts);
            TextPlacement split = Select(Required);
            Assert.True(split.Feasible, split.Reason);
            Assert.True(split.CpuExperts);
            Assert.Equal(new[] { "cuda:1", "cuda:0" }, split.Devices);
            Assert.Equal(demand.ContextTokens, split.ContextTokens);
            Assert.True(split.AssumedContext);
            Assert.Null(split.PromptTokens);
            Assert.Equal(257, split.MaxNewTokens);
            Assert.Equal(original.Stages, split.Stages);
            Assert.Equal(original.RequiredBytes, split.RequiredBytes);
            Assert.Equal(new[] { true, false }, split.Qwen4Stages!.Offloaded);
            Assert.Same(split, ExpertOffloadSetup.CheckPrefetch(split, Required));
            Assert.False(Select(Required with { CpuCompute = "off" }).Feasible);
            Assert.False(Select(Required with { CpuOffload = "off" }).Feasible);
            Assert.False(Select(Required with { StorageOffload = "off" }).Feasible);

            TextPlacement resolved = Qwen4StagePlacement.Select(header, demand with { RequireAllDevices = true },
                [Primary, Primary with { Device = "cuda:0" }], Required, TextPlacementMode.Auto,
                fallback with { AssumedContext = false, PromptTokens = 33 });
            Assert.Equal(TextPlacementMode.Split, resolved.Mode);
            Assert.False(resolved.AssumedContext);
            Assert.Equal(33, resolved.PromptTokens);
            Assert.Equal(257, resolved.MaxNewTokens);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static TextPlacement Single(MemoryPolicy policy, TextPlacementMode mode = TextPlacementMode.Auto,
        int fixedMb = -1, bool cpuKernels = true, bool? casts = null)
    {
        TextPlacementDemand demand = new(2 * GiB, 1200 * MiB, 2, 0, 8192)
        {
            SplitExpertOffload = true, ExpertsHostRunnable = cpuKernels,
        };
        demand = TextPlacementProbe.ForQwen4Cache(demand, mode, policy, fixedMb);
        demand = Qwen4StagePlacement.ForResidentLoader(demand, Primary);
        TextPlacement result = TextPlacementProbe.PlanSnapshot(demand, null, [Primary], mode, policy,
            32 * GiB, null, 16, cacheWeightCasts: casts);
        result = Qwen4StagePlacement.WithCastPolicy(result, policy, casts);
        return result.Mode == TextPlacementMode.Offload
            ? Qwen4StagePlacement.WithPrefetchCapacity(result, [600 * MiB, 600 * MiB], 2)
            : result;
    }
}
