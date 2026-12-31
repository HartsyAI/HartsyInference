using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Header fixture from unsloth/Qwen3.6-35B-A3B-GGUF a483e9e6cbd595906af30beda3187c2663a1118c, UD-Q4_K_XL.</summary>
public sealed class HybridMemoryTests
{
    private const long GiB = 1L << 30;
    private const long FileBytes = 22_360_456_160;

    [Fact]
    public void PackedAdmissionDoesNotChargeFullExpansion()
    {
        HybridMemoryProfile packed = Profile(true);
        Assert.Equal(FileBytes - 10_990_048, packed.Mapped);
        Assert.Equal(52.1, Math.Round(FileBytes * 2.5 / GiB, 1));
        long ram = (long)(36.4 * GiB);
        TextPlacement fit = Plan(packed, ram);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(TextPlacementMode.Offload, fit.Mode);
        Assert.True(fit.HostRequiredBytes < ram);
        Assert.True(fit.CpuExperts);
        TextPlacement impossible = Plan(packed, GiB);
        Assert.False(impossible.Feasible);
        Assert.Contains("host RAM", impossible.Reason);
        Assert.Contains("Free", impossible.Reason);
        HybridMemoryProfile expanded = Profile(false);
        Assert.True(expanded.Conversion > 129 * GiB);
        Assert.False(Plan(expanded, ram).Feasible);
    }

    [Fact]
    public void RequiredPrefetchChoosesTheSameExpertCacheAsForcedOffloadOnARoomyGpu()
    {
        HybridMemoryProfile packed = Profile(true) with { WeightCasts = new([], GiB, GiB) };
        MemoryPolicy policy = MemoryPolicy.Resolve(null, new() { Prefetch = "on", ExpertCacheVram = "2GiB" });
        TextPlacement PlanMode(TextPlacementMode mode, MemoryPolicy limits) =>
            TextPlacementProbe.PlanSnapshot(new(0, 0, 40, 0, 8192, 131072), packed,
                [new("cuda:0", 48 * GiB)], mode, limits, 36 * GiB, 80 * GiB, 128);

        TextPlacement auto = PlanMode(TextPlacementMode.Auto, policy);
        TextPlacement explicitPlan = PlanMode(TextPlacementMode.Offload, policy);
        Assert.True(auto.Feasible, auto.Reason);
        Assert.Equal(TextPlacementMode.Offload, auto.Mode);
        Assert.True(auto.CpuExperts);
        Assert.False(auto.CacheWeightCasts);
        Assert.Equal(2 * GiB, auto.ExpertBudgetBytes);
        Assert.Equal(explicitPlan.RequiredBytes, auto.RequiredBytes);
        Assert.Equal(explicitPlan.HostRequiredBytes, auto.HostRequiredBytes);
        Assert.Equal(explicitPlan.CommitBytes, auto.CommitBytes);
        Assert.Equal(explicitPlan.ExpertHostBudgetBytes, auto.ExpertHostBudgetBytes);
        Assert.Same(auto, ExpertOffloadSetup.CheckPrefetch(auto, policy, autoCandidate: true));
        Assert.Same(auto, ExpertOffloadSetup.CheckPrefetch(auto, policy));
        Assert.Equal(MemoryFitVerdict.Streamed, MemoryEstimationService.FitFromPlacement(auto, VramTier.Auto).Verdict);
        TextService.ValidateReuse(auto, policy, new TextRequest { Messages = [], Memory = policy, Placement = "auto" });

        Assert.Equal(TextPlacementMode.Gpu, PlanMode(TextPlacementMode.Auto, policy with { Prefetch = "off" }).Mode);
        Assert.Equal(TextPlacementMode.Gpu, PlanMode(TextPlacementMode.Auto, policy with { Prefetch = null }).Mode);
        Assert.False(PlanMode(TextPlacementMode.Auto, policy with { ExpertCacheVram = "1MiB" }).Feasible);
    }

    [Fact]
    public void RequiredPrefetchCanUseAnotherEligibleGpuWhenThePrimaryCannotHoldACache()
    {
        HybridMemoryProfile facts = new(12 * GiB, 3 * GiB, GiB, 0, 2 * GiB, 10 * GiB, 0, 0, GiB, 0);
        MemoryPolicy policy = new() { Prefetch = "on", ExpertCacheVram = "1GiB" };
        TextPlacement Candidate(string key)
        {
            long room = key == "cuda:0" ? 2 * GiB : 32 * GiB;
            TextPlacement plan = TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, 8192), facts,
                [new(key, room)], TextPlacementMode.Auto, policy, 32 * GiB, null, 16);
            return ExpertOffloadSetup.CheckPrefetch(plan, policy, autoCandidate: true);
        }

        (string device, TextPlacement selected) = TextService.SelectAutoGpu("cuda:0", [], () => ["cuda:1"], Candidate);
        Assert.Equal("cuda:1", device);
        Assert.True(selected.Feasible, selected.Reason);
        Assert.Equal(TextPlacementMode.Offload, selected.Mode);
        Assert.Equal(GiB, selected.ExpertBudgetBytes);
        Assert.Equal([false, true], selected.AutoCandidates.Select(c => c.Feasible));
    }

    [Fact]
    public void RequiredPrefetchCannotOverrideForcedPlacementOrUnsupportedExpertKernels()
    {
        HybridMemoryProfile facts = new(12 * GiB, 3 * GiB, GiB, 0, 2 * GiB, 10 * GiB, 0, 0, GiB, 0)
        {
            WeightCasts = new([], GiB, GiB), DeviceExpertMisses = true,
        };
        MemoryPolicy policy = new() { Prefetch = "on" };
        TextPlacement PlanMode(MemoryPolicy limits, TextPlacementMode mode = TextPlacementMode.Auto, bool? casts = null,
            string device = "cuda:0", bool cpuKernels = true) => TextPlacementProbe.PlanSnapshot(
                new(0, 0, 4, 0, 8192) { ExpertsHostRunnable = cpuKernels }, facts, [new(device, 32 * GiB)],
                mode, limits, 32 * GiB, null, 16, cacheWeightCasts: casts);

        foreach (TextPlacement plan in new[]
        {
            PlanMode(policy, TextPlacementMode.Gpu),
            PlanMode(policy, casts: true),
            PlanMode(policy with { CpuCompute = "off" }),
            PlanMode(policy with { CpuOffload = "off" }),
            PlanMode(policy, device: "vulkan:0"),
            PlanMode(policy, cpuKernels: false),
        })
        {
            Assert.True(plan.Feasible, plan.Reason);
            Assert.Equal(TextPlacementMode.Gpu, plan.Mode);
            Assert.False(ExpertOffloadSetup.CheckPrefetch(plan, policy, autoCandidate: true).Feasible);
            Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(plan, policy));
        }
        Assert.False(PlanMode(policy, TextPlacementMode.Split).Feasible);
    }

    [Fact]
    public void MappedMissesAndCpuExecutionAreIndependent()
    {
        HybridMemoryProfile packed = Profile(true);
        TextPlacement plan = Plan(packed, 8 * GiB, new MemoryPolicy { CpuCompute = "off", ExpertCacheRam = "128MiB" });
        Assert.True(plan.Feasible, plan.Reason);
        Assert.True(plan.StorageBacked);
        Assert.False(plan.CpuExperts);
        Assert.Equal(0L, plan.ExpertHostBudgetBytes);
        TextPlacement roomy = Plan(packed, 36 * GiB, new MemoryPolicy { ExpertCacheRam = "128MiB" });
        Assert.Equal(128L << 20, roomy.ExpertHostBudgetBytes);
        Assert.False(Plan(packed, 8 * GiB, new MemoryPolicy { StorageOffload = "off" }).Feasible);
        Assert.False(Plan(packed, 36 * GiB, new MemoryPolicy { CpuOffload = "off" }).Feasible);
        Assert.False(Plan(packed, 36 * GiB, new MemoryPolicy { VramLimit = "1GiB" }).Feasible);
    }

    [Fact]
    public void FailedAutoExplainsBothBudgetsWithoutCarryingStaleErrorsIntoASuccess()
    {
        TextPlacement failed = Plan(Profile(true), GiB);
        const string cpu = "CPU prefill needs 26 GiB.";
        TextPlacement rejection = TextPlacementProbe.IncludeCpuRejection(failed, cpu);
        Assert.Contains(failed.Reason, rejection.Reason);
        Assert.Contains(cpu, rejection.Reason);
        Assert.Same(failed, TextPlacementProbe.IncludeCpuRejection(failed, null));
        TextPlacement fits = Plan(Profile(true), 36 * GiB);
        Assert.True(fits.Feasible);
        Assert.Same(fits, TextPlacementProbe.IncludeCpuRejection(fits, cpu));
    }

    [Fact]
    public void DeviceRecheckCountsOnlyReusablePoolPages()
    {
        DeviceMemoryUsage memory = new(GiB, 12 * GiB, 8 * GiB, 7 * GiB, 5 * GiB, GiB);
        Assert.Equal(2 * GiB, TextService.UsableDeviceBytes(memory));
        Assert.Equal(0, TextService.UsableDeviceBytes(memory with { FreeBytes = 0, PoolUsedBytes = 8 * GiB }));
        Assert.Null(TextService.UsableDeviceBytes(memory with { TotalBytes = 0 }));
    }

    [Fact]
    public void AModelSwitchCreditsOnlyMeasuredWeightsOfAnIdleLocalSlot()
    {
        IBackend backend = DispatchProxy.Create<IBackend, SwitchBackend>();
        TextDeviceSlot slot = new() { Backend = backend, LoadedPath = "old.gguf" };
        Assert.Equal(2 * GiB, TextService.ReplaceableWeights(slot, "cuda:0", "new.gguf"));
        Assert.Equal(0, TextService.ReplaceableWeights(slot, "cuda:1", "new.gguf"));
        slot.EnterLease();
        try
        {
            Assert.Equal(0, TextService.ReplaceableWeights(slot, "cuda:0", "new.gguf"));
        }
        finally
        {
            slot.ExitLease();
        }
        ((SwitchBackend)backend).WeightBytes = -1;
        Assert.Equal(0, TextService.ReplaceableWeights(slot, "cuda:0", "new.gguf"));
    }

    public class SwitchBackend : DispatchProxy
    {
        internal long WeightBytes { get; set; } = 2 * GiB;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_DeviceKey" => "cuda:0",
            nameof(IBackend.GetDeviceMemoryUsage) => new DeviceMemoryUsage(GiB, 12 * GiB, 9 * GiB, 6 * GiB, WeightBytes, GiB),
            _ => throw new InvalidOperationException(targetMethod?.Name),
        };
    }

    [Fact]
    public void AllowListDoesNotPinTheEngineToItsInitialDevice()
    {
        using InferenceEngine engine = new("auto", new EngineOptions { Memory = new MemoryPolicy { Devices = ["cuda:2", "cuda:1"] } });
        Assert.Equal("cuda:2", engine.BackendSelector);
        Assert.Equal("auto", engine.RequestedBackend);
        engine.SetBackend("cuda:1");
        Assert.Equal("cuda:1", engine.RequestedBackend);
        Assert.Throws<ArgumentException>(() => engine.SetBackend("cuda:0"));
        Assert.Equal("cuda:1", engine.RequestedBackend);
    }

    [Fact]
    public void ResidentCandidatesBeatOffloadAndTiesRetainThePrimary()
    {
        TextPlacement streamed = Plan(Profile(true), 8 * GiB);
        TextPlacement resident = streamed with { Mode = TextPlacementMode.Gpu, StorageBacked = false, CpuExperts = false };
        TextPlacement split = resident with { Mode = TextPlacementMode.Split };
        Assert.True(TextService.PreferCandidate(resident, split));
        Assert.True(TextService.PreferCandidate(split, streamed));
        Assert.False(TextService.PreferCandidate(resident with { Feasible = false }, streamed));
        Assert.False(TextService.PreferCandidate(streamed, streamed));
        Assert.False(TextService.PreferCandidate(split, resident));
    }

    [Fact]
    public void PoliciesCannotRelaxServerRestrictions()
    {
        MemoryPolicy server = new() { Devices = ["cuda:1", "cuda:2"], CpuCompute = "off", RamLimit = "8GiB", VramReserve = "2GiB" };
        MemoryPolicy request = new() { Devices = ["cuda:2"], RamLimit = "12GiB", VramReserve = "512MiB" };
        MemoryPolicy combined = MemoryPolicy.Resolve(server, request);
        Assert.Equal(8 * GiB, combined.RamLimitBytes);
        Assert.Equal(2 * GiB, combined.VramReserveBytes);
        Assert.False(combined.AllowsCpuCompute);
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, request with { Devices = ["cuda:0"] }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, request with { CpuCompute = "on" }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, request with { Devices = ["cuda:1", "cuda:01"] }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, request with { RamLimit = "-2GiB" }));
    }

    [Fact]
    public void SingleLargeLayerFailsEvenWhenAggregateFits()
    {
        TextPlacementDemand demand = new(9 * GiB, 0, 3, 0, 1) { LayerBytes = [GiB, 7 * GiB, GiB] };
        TextPlacement split = TextPlacementPlanner.Plan(demand, [new("cuda:0", 7 * GiB), new("cuda:1", 7 * GiB)],
            16 * GiB, TextPlacementMode.Split);
        Assert.False(split.Feasible);
        Assert.Equal(2, split.Stages!.Count);
        Assert.Equal(split.Stages[0].EndLayer, split.Stages[1].StartLayer);
    }

    [Fact]
    public void FailedResidentPreloadRepricesMissesWithFreshReadingsAndOriginalRestrictions()
    {
        HybridMemoryProfile profile = Profile(true) with { DeviceExpertMisses = true };
        TextPlacementDemand demand = new(0, 0, 40, 0, 8192, 131072);
        MemoryPolicy policy = MemoryPolicy.Resolve(null, new()
        {
            Devices = ["cuda:1"], CpuCompute = "off", PinnedRamLimit = "0", RamLimit = "36GiB", VramLimit = "40GiB",
        });
        TextPlacement initial = TextPlacementProbe.PlanSnapshot(demand, profile, [new("cuda:1", 40 * GiB)],
            TextPlacementMode.Auto, policy, 36 * GiB, 80 * GiB, 128);
        Assert.True(initial.Feasible, initial.Reason);
        Assert.Equal(TextPlacementMode.Gpu, initial.Mode);
        TextRequest request = new() { Messages = [], Placement = "auto", Device = "cuda:1", Memory = policy };
        OutOfVramException failure = new("upload");
        TextRequest retry = Assert.IsType<TextRequest>(TextService.HybridOffloadRetry(initial, request, policy,
            new InvalidOperationException("upload", failure)));
        Assert.Equal("offload", retry.Placement);
        Assert.Equal(request.Device, retry.Device);
        Assert.Equal(profile.Experts / 2, retry.Memory!.ExpertCacheVramBytes);
        Assert.Equal(policy, retry.Memory with { ExpertCacheVram = null });

        TextPlacement Replan(long gpu) => TextPlacementProbe.PlanSnapshot(demand, profile, [new("cuda:1", gpu)],
            TextPlacementModes.Parse(retry.Placement), retry.Memory, 36 * GiB, 80 * GiB, 128);
        TextPlacement slower = Replan(16 * GiB);
        Assert.True(slower.Feasible, slower.Reason);
        Assert.False(slower.CpuExperts);
        Assert.Equal(0, slower.ExpertHostBudgetBytes);
        Assert.InRange(slower.ExpertBudgetBytes, TextPlacementPlanner.MinExpertBudgetBytes, profile.Experts / 2);
        Assert.True(slower.ExpertUploadBytes > 0);
        Assert.False(Replan(GiB).Feasible);
        Assert.Null(TextService.HybridOffloadRetry(initial, retry, retry.Memory, failure));
        Assert.Null(TextService.HybridOffloadRetry(slower, request, policy, failure));
        Assert.Null(TextService.HybridOffloadRetry(initial with { Hybrid = profile with { Experts = 0 } }, request, policy, failure));
        Assert.Null(TextService.HybridOffloadRetry(initial, request with { Placement = "gpu" }, policy, failure));
        Assert.Null(TextService.HybridOffloadRetry(initial, request with { CacheWeightCasts = true }, policy, failure));
        Assert.Null(TextService.HybridOffloadRetry(initial, request, policy with { AllowFallback = false }, failure));
        Assert.Null(TextService.HybridOffloadRetry(initial, request, policy with { CpuOffload = "off" }, failure));
        Assert.Null(TextService.HybridOffloadRetry(initial, request, policy, new AggregateException(failure, new OperationCanceledException())));
        Assert.Null(TextService.HybridOffloadRetry(initial, request, policy, new InvalidDataException("corrupt", failure)));
        Assert.Null(TextService.HybridOffloadRetry(initial, request, policy, new OutOfVramException("fatal") { RetryCannotHelp = true }));
        MemoryPolicy fixedCache = policy with { ExpertCacheVram = "768MiB" };
        Assert.Same(fixedCache, TextService.HybridOffloadRetry(initial, request, fixedCache, failure)!.Memory);
    }

    [Fact]
    public void OnlyAnAutomaticCacheCanShrinkAfterAnUploadFailure()
    {
        TextPlacement plan = Plan(Profile(true), 36 * GiB);
        OutOfVramException failure = new("upload");
        MemoryPolicy retry = Assert.IsType<MemoryPolicy>(TextService.SmallerExpertCache(plan, new(), failure));
        Assert.True(retry.ExpertCacheVramBytes < plan.ExpertBudgetBytes);
        Assert.True(retry.ExpertCacheVramBytes >= TextPlacementPlanner.MinExpertBudgetBytes);
        Assert.Null(TextService.SmallerExpertCache(plan, retry, failure));
        Assert.Null(TextService.SmallerExpertCache(plan, new() { AllowFallback = false }, failure));
        Assert.Null(TextService.SmallerExpertCache(plan, new(), new OperationCanceledException()));
        Assert.Null(TextService.SmallerExpertCache(plan, new(), new InvalidDataException()));
        Assert.Null(TextService.SmallerExpertCache(plan with { Mode = TextPlacementMode.Gpu }, new(), failure));
    }

    [Fact]
    public void MissingRamAndExhaustedRamHaveDifferentDiagnoses()
    {
        HybridMemoryProfile profile = Profile(true);
        TextPlacement Check(long? free) => TextPlacementProbe.PlanSnapshot(new(0, 0, 40, 0, 8192, 131072),
            profile, [new("cuda:0", 24 * GiB)], TextPlacementMode.Auto, new(), free, 80 * GiB, 128);
        Assert.True(Check(null).TelemetryMissing);
        TextPlacement zero = Check(0);
        Assert.False(zero.TelemetryMissing);
        Assert.False(zero.Feasible);
        Assert.Contains("host RAM", zero.Reason);
    }

    [Fact]
    public void MixedFormatsOnlyPromoteUnsupportedProjectionsAndTiedStorageIsCountedOnce()
    {
        GgufTensorDescriptor[] tensors =
        [
            new() { Name = "token_embd.weight", Shape = new TensorShape(256, 256), DType = DType.Q4_K, GgufTypeId = 0, RelativeOffset = 0 },
            new() { Name = "blk.0.attn_q.weight", Shape = new TensorShape(256, 256), DType = DType.Q5_K, GgufTypeId = 0, RelativeOffset = 0 },
        ];
        BackendCapabilities caps = new() { Name = "fixture", SupportsQuantized = true, QuantizedTypes = new HashSet<DType> { DType.Q4_K } };
        HybridMemoryProfile profile = HybridMemoryProfile.Measure(tensors, caps, false, 0, 0, 0, 8192);
        Assert.Equal(2L * 256 * 256 * sizeof(float), profile.Execution);
        Assert.Equal(DType.Q4_K.ComputeByteCount(256 * 256) + 256 * 256 * sizeof(float), profile.DeviceWeights);
        HybridMemoryProfile graph = HybridMemoryProfile.Measure(tensors, caps, false, 0, 0, 0, 8192, graph: true);
        Assert.Equal(256L * 256 * sizeof(float), graph.GraphEmbeddingBytes);
        Assert.Equal(profile.DeviceWeights + graph.GraphEmbeddingBytes, graph.DeviceWeights);
        Assert.Equal(profile.Execution, graph.Execution);
    }

    [Fact]
    public void DenseCudaKeepsWeightsAndReservesWhenOnlyTheGraphEmbeddingDoesNotFit()
    {
        HybridMemoryProfile dense = new(4 * GiB, 3 * GiB, 3 * GiB, 0, 8 * GiB, 0, 0, 0, 0, 0)
        {
            GraphEmbeddingBytes = 2 * GiB,
        };
        TextPlacement Check(long free, bool? graph = null, bool? fallback = null, long ram = 24 * GiB) =>
            TextPlacementProbe.PlanSnapshot(new(0, 0, 32, 0, 8192, 131072), dense, [new("cuda:0", free)],
                TextPlacementMode.Auto, new() { AllowFallback = fallback }, ram, 48 * GiB, 4096, graphDecode: graph);

        TextPlacement full = Check(12 * GiB);
        Assert.True(full.Feasible);
        Assert.False(full.Hybrid!.Value.EagerDecodeOnly);
        TextPlacement eager = Check(full.RequiredBytes - 1);
        Assert.True(eager.Feasible, eager.Reason);
        Assert.True(eager.Hybrid!.Value.EagerDecodeOnly);
        Assert.Equal(6 * GiB, eager.Hybrid.Value.DeviceWeights);
        Assert.Equal(full.RequiredBytes - 2 * GiB, eager.RequiredBytes);
        Assert.True(Check(eager.RequiredBytes).Feasible);
        Assert.False(Check(eager.RequiredBytes - 1).Feasible);
        Assert.False(Check(eager.RequiredBytes, graph: true).Feasible);
        Assert.False(Check(eager.RequiredBytes, fallback: false).Feasible);
        Assert.False(Check(eager.RequiredBytes, ram: GiB).Feasible);
        Assert.True(Check(12 * GiB, graph: false).Hybrid!.Value.EagerDecodeOnly);
    }

    [Fact]
    public void EagerQ8RepricesHostCopiesAndKeepsProjectorAndConversionHeadroom()
    {
        HybridMemoryProfile dense = new(4 * GiB, 6 * GiB, 5 * GiB, 0, 8 * GiB, 0, 0, 0, 0, 0)
        {
            GraphEmbeddingBytes = 2 * GiB,
            PackedGatherBytes = 2 * GiB,
            ProjectorLoad = 4 * GiB,
        };
        TextPlacement Check(long ram) => TextPlacementProbe.PlanSnapshot(new(0, 0, 32, 0, 8192, 131072),
            dense, [new("cuda:0", 12 * GiB)], TextPlacementMode.Auto, new(), ram, 48 * GiB, 4096);

        TextPlacement eager = Check(5 * GiB);
        Assert.True(eager.Feasible, eager.Reason);
        HybridMemoryProfile adjusted = eager.Hybrid!.Value;
        Assert.True(adjusted.EagerDecodeOnly);
        Assert.Equal(3 * GiB, adjusted.Execution);
        Assert.Equal(4 * GiB, adjusted.Conversion);
        Assert.Equal(2 * GiB, adjusted.ProjectorLoad);
        Assert.False(Check(4 * GiB).Feasible);
    }

    [Fact]
    public void GraphicsAllocationsCanExhaustCommitWhilePhysicalRamFits()
    {
        HybridMemoryProfile facts = new(8 * GiB, 2 * GiB, GiB, 0, 6 * GiB, 0, 0, 0, 0, 0);
        TextPlacement Check(long? commit) => TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, 8192), facts,
            [new("cuda:0", 12 * GiB)], TextPlacementMode.Auto, new(), 24 * GiB, commit, 16);
        Assert.True(Check(null).Feasible);
        TextPlacement denied = Check(8 * GiB);
        Assert.False(denied.Feasible);
        Assert.Contains("commit", denied.Reason);
        Assert.Equal(9 * GiB, denied.CommitBytes);
        Assert.True(Check(9 * GiB).Feasible);
    }

    [Fact]
    public void CommitLimitsTheGpuExpertCacheBeforeRefusingAnAutomaticLoad()
    {
        HybridMemoryProfile facts = new(12 * GiB, 3 * GiB, GiB, 0, 2 * GiB, 10 * GiB, 0, 0, GiB, 0);
        TextPlacement PlanMode(TextPlacementMode mode) => TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, 8192), facts,
            [new("cuda:0", 16 * GiB)], mode, new(), 32 * GiB, 9 * GiB, 16);
        TextPlacement fit = PlanMode(TextPlacementMode.Auto);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(TextPlacementMode.Offload, fit.Mode);
        Assert.Equal(3 * GiB, fit.ExpertBudgetBytes);
        Assert.Equal(GiB, fit.ExpertUploadBytes);
        Assert.Equal(0L, fit.ExpertHostBudgetBytes);
        Assert.Equal(9 * GiB, fit.CommitBytes);
        Assert.False(PlanMode(TextPlacementMode.Gpu).Feasible);
    }

    [Theory]
    [InlineData(1, "on", 0)]
    [InlineData(1, "off", 4)]
    [InlineData(16, "on", 4)]
    [InlineData(15, "on", 0)]
    [InlineData(17, "on", 544)]
    [InlineData(32, "on", 1024)]
    [InlineData(1024, "off", 1024)]
    public void ColdPrefillMakesRoomForDistinctMissesWithoutChargingTheCacheTwice(int prompt, string cpu, int uploadMiB)
    {
        HybridMemoryProfile facts = new(12 * GiB, GiB, GiB, 0, 2 * GiB, 10 * GiB, 0, 0, GiB, 0)
        {
            Routing = (256, 8),
        };
        MemoryPolicy policy = new() { CpuCompute = cpu, PinnedRamLimit = "0" };
        TextPlacement Forecast(long room) => TextPlacementProbe.PlanSnapshot(new(0, 0, 10, 0, 8192), facts,
            [new("cuda:0", room)], TextPlacementMode.Auto, policy, 12 * GiB, null, prompt);
        long upload = (long)uploadMiB << 20;
        long room = 2 * GiB + TextPlacementPlanner.ReserveBytes + TextPlacementPlanner.MinExpertBudgetBytes + upload;
        TextPlacement fit = Forecast(room);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(upload, fit.ExpertUploadBytes);
        Assert.Equal(room, fit.RequiredBytes);
        Assert.Equal(TextPlacementPlanner.MinExpertBudgetBytes, fit.ExpertBudgetBytes);
        Assert.Equal(GiB + GiB / 2 + Math.Min(GiB, (long)prompt * (32L << 20)), fit.HostRequiredBytes);
        Assert.False(Forecast(room - 1).Feasible);
        TextPlacement resident = Forecast(20 * GiB);
        Assert.Equal(TextPlacementMode.Gpu, resident.Mode);
        Assert.Equal(0L, resident.ExpertUploadBytes);
    }

    [Fact]
    public void GrowthSlackAbsorbsTheUncachedPartOfAnExpertLayer()
    {
        long cache = 4 * GiB - GiB / 8;
        long row = 65536;
        long basePeak = (8192 + 12288) * row + TextPlacementPlanner.ReserveBytes;
        HybridMemoryProfile facts = new(4 * GiB, 0, 0, 0, 0, 4 * GiB, row, 0, GiB, 0)
        {
            Routing = (128, 8), Growth = (8192, 8192 + 12288),
        };
        TextPlacement cold = TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, 12288), facts,
            [new("cuda:0", basePeak + cache)], TextPlacementMode.Auto, new(), 16 * GiB, null, 8100, 0);
        Assert.True(cold.Feasible, cold.Reason);
        Assert.Equal(cache, cold.ExpertBudgetBytes);
        Assert.Equal(0L, cold.ExpertUploadBytes);
        Assert.Equal(basePeak + cache, cold.RequiredBytes);
        TextPlacement warm = TextService.ForecastHybridRun(cold, new(), 8100, 2000, 8192, 32768, 8192,
            false, false, false, 16 * GiB, null, cold.RequiredBytes);
        Assert.True(warm.Feasible, warm.Reason);
        Assert.Equal(cold.RequiredBytes, warm.RequiredBytes);
        Assert.Equal(0L, warm.ExpertUploadBytes);
    }

    [Fact]
    public void DeviceOnlyOffloadRequiresAnExecutableExpertLayoutWhenTheCpuCannotReadTheFormat()
    {
        Dictionary<string, GgufTensorDescriptor> tensors = [];
        foreach (string part in new[] { "gate", "up", "down" })
        {
            string name = $"blk.0.ffn_{part}_exps.weight";
            tensors.Add(name, new GgufTensorDescriptor
            {
                Name = name, DType = DType.Q3_K, Shape = new TensorShape(256, 256, 128), GgufTypeId = 0, RelativeOffset = 0,
            });
        }
        BackendCapabilities caps = new() { Name = "cuda", SupportsQuantized = true };
        bool supports = HybridMemoryProfile.CanUploadExperts(tensors, 1, 128, caps);
        Assert.True(supports);
        Assert.False(HybridMemoryProfile.CanUploadExperts(tensors, 1, 64, caps));
        Assert.False(HybridMemoryProfile.CanUploadExperts(tensors, 2, 128, caps));
        tensors.Remove("blk.0.ffn_down_exps.weight");
        Assert.False(HybridMemoryProfile.CanUploadExperts(tensors, 1, 128, caps));
        TextPlacementDemand demand = new(0, 0, 4, 0, 8192) { ExpertsHostRunnable = false, ExpertsHostReason = "No CPU kernel." };
        TextPlacement Plan(bool device, MemoryPolicy policy) => TextPlacementProbe.PlanSnapshot(demand,
            new HybridMemoryProfile(8 * GiB, GiB, GiB, 0, GiB, 8 * GiB, 0, 0, GiB, 0)
            {
                Routing = (128, 4), DeviceExpertMisses = device,
            }, [new("cuda:0", 5 * GiB)], TextPlacementMode.Auto, policy, 12 * GiB, null, 1);

        TextPlacement fit = Plan(supports, new MemoryPolicy { CpuCompute = "off" });
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(TextPlacementMode.Offload, fit.Mode);
        Assert.False(fit.CpuExperts);
        Assert.Equal(GiB / 128, fit.ExpertUploadBytes);
        Assert.False(Plan(false, new MemoryPolicy { CpuCompute = "off" }).Feasible);
        Assert.False(Plan(supports, new MemoryPolicy { CpuOffload = "off" }).Feasible);
    }

    [Fact]
    public void DraftExpertWeightsStayMappedAndExpandedButHaveNoDeviceCacheEntries()
    {
        GgufTensorDescriptor Tensor(string name) => new()
        {
            Name = name, DType = DType.Q4_K, Shape = new TensorShape(256, 256, 2), GgufTypeId = 0, RelativeOffset = 0,
        };
        GgufTensorDescriptor[] tensors = [Tensor("blk.0.ffn_gate_exps.weight"), Tensor("blk.1.ffn_gate_exps.weight")];
        BackendCapabilities caps = new() { Name = "fixture", SupportsQuantized = false };
        HybridMemoryProfile facts = HybridMemoryProfile.Measure(tensors, caps, false, 0, 0, 0, 8192, trunkLayers: 1);
        const long elements = 256 * 256 * 2;
        Assert.Equal(2 * DType.Q4_K.ComputeByteCount(elements), facts.Mapped);
        Assert.Equal(2 * elements * sizeof(float), facts.Execution);
        Assert.Equal(elements * sizeof(float), facts.Experts);
        Assert.Equal(facts.Experts, facts.LargestExpertLayer);
    }

    [Theory]
    [InlineData(8184, true, null, false)]
    [InlineData(8185, true, null, true)]
    [InlineData(8185, true, false, false)]
    [InlineData(8185, false, null, false)]
    [InlineData(128, true, true, true)]
    [InlineData(128, false, true, false)]
    public void ColdAndWarmHybridPlansUseTheExecutorPrecisionAcrossGrowth(int prompt, bool capable, bool? preference, bool half)
    {
        const int reply = 11000;
        (long initial, long final, long simultaneous) = HybridMemoryProfile.CacheRows(8192, 32768, prompt, reply);
        Assert.True(simultaneous > final);
        HybridMemoryProfile facts = new(0, 0, final * 32, 0, 0, 0, 8, 32, 0, 0)
        {
            Growth = (initial, simultaneous),
        };
        MemoryPolicy policy = new() { RamReserve = "0" };
        TextPlacement cold = TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, (int)final, 1), facts,
            [new("cuda:0", 12 * GiB)], TextPlacementMode.Auto, policy, GiB, null, prompt,
            supportsF16KvCache: capable, kvF16Preference: preference) with { PromptTokens = prompt };
        Assert.True(cold.Feasible, cold.Reason);
        Assert.Equal(half ? "F16" : "F32", cold.KvCacheType);
        Assert.Equal(cold.KvCacheType, TextPlacementCandidate.Capture("cuda:0", cold).KvCacheType);
        Assert.False(TextService.HybridKvChanged(cold, capable, preference));
        Assert.True(TextService.HybridKvChanged(cold, true, !half));
        Assert.Equal(facts, cold.Hybrid);
        Assert.Equal("KV growth", cold.HostPeakPhase);
        Assert.Equal(simultaneous * (half ? 16 : 32), cold.HostRequiredBytes);
        Assert.Equal(simultaneous * (half ? 4 : 8) + TextPlacementPlanner.ReserveBytes, cold.RequiredBytes);

        TextPlacement Warm(bool next) => TextService.ForecastHybridRun(cold, policy, prompt, reply, 8192, 32768, 8192,
            currentF16: false, populated: false, nextF16: next, host: GiB, commit: null, device: 12 * GiB);
        TextPlacement warm = Warm(half);
        Assert.True(warm.Feasible, warm.Reason);
        Assert.Equal(cold.KvCacheType, warm.KvCacheType);
        Assert.Equal(cold.HostRequiredBytes, warm.HostRequiredBytes);
        Assert.Equal(cold.RequiredBytes, warm.RequiredBytes);
        Assert.Equal(simultaneous * 8 + TextPlacementPlanner.ReserveBytes, Warm(false).RequiredBytes);
        Assert.Equal(simultaneous * 4 + TextPlacementPlanner.ReserveBytes, Warm(true).RequiredBytes);
    }

    [Fact]
    public void HalfKvAdmitsOnlyTheVerifiedCudaPathAndPreservesNonCacheBytes()
    {
        const int prompt = 9000, rows = 9216;
        const long row = 65536, weights = 2 * GiB, state = 1 << 20;
        HybridMemoryProfile facts = new(0, 3 * state, weights + state + row * rows, state, weights, 0, row, row, 0, 0)
        {
            Growth = (rows, 0),
        };
        long available = weights + state + row / 2 * rows + prompt + TextPlacementPlanner.ReserveBytes;
        TextPlacement Plan(string device, bool support) =>
            TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, rows, 1), facts, [new(device, available)],
                TextPlacementMode.Gpu, new MemoryPolicy { RamReserve = "0" }, 8 * GiB, null, prompt, supportsF16KvCache: support);
        TextPlacement fit = Plan("cuda:1", true);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(available, fit.RequiredBytes);
        Assert.Equal(weights + state + row / 2 * rows + prompt, fit.HostRequiredBytes);
        Assert.Equal("F16", fit.KvCacheType);
        Assert.False(Plan("cuda:1", false).Feasible);
        TextPlacement vulkan = Plan("vulkan:1", true);
        Assert.False(vulkan.Feasible);
        Assert.Equal("F32", vulkan.KvCacheType);
    }

    [Fact]
    public void ColdAndWarmCachePeaksUseTheSameGrowthSchedule()
    {
        (long initial, long final, long simultaneous) = HybridMemoryProfile.CacheRows(8192, 32768, 8100, 5000);
        Assert.Equal(8192, initial);
        Assert.Equal(18432, final);
        Assert.Equal(12288 + 18432, simultaneous);
        HybridMemoryProfile facts = new(0, 0, final * 32, 0, 0, 0, 8, 32, 0, 0)
        {
            Growth = (initial, simultaneous),
        };
        TextPlacement plan = TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, (int)final, 1), facts,
            [new("cuda:0", 12 * GiB)], TextPlacementMode.Auto, new MemoryPolicy { RamReserve = "0" }, GiB, null, 8100);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal("KV growth", plan.HostPeakPhase);
        Assert.Equal(simultaneous * 32, plan.HostRequiredBytes);
        Assert.Equal(simultaneous * 8 + TextPlacementPlanner.ReserveBytes, plan.RequiredBytes);
        Assert.Throws<ArgumentException>(() => HybridMemoryProfile.CacheRows(8192, 32768, 32000, 1024));
    }

    private static TextPlacement Plan(HybridMemoryProfile profile, long free, MemoryPolicy? policy = null) =>
        TextPlacementProbe.PlanSnapshot(new TextPlacementDemand(0, 0, 40, 0, 8192, 131072), profile,
            [new("cuda:0", 11 * GiB)], TextPlacementMode.Auto, MemoryPolicy.Resolve(null, policy), free, 80 * GiB, 128);

    private static HybridMemoryProfile Profile(bool packed)
    {
        List<GgufTensorDescriptor> tensors = [];
        void Add(string name, DType type, params long[] dims) =>
            tensors.Add(new() { Name = name, DType = type, Shape = new TensorShape(dims), GgufTypeId = 0, RelativeOffset = 0 });

        Add("token_embd.weight", DType.Q8_0, 2048, 248320);
        Add("output.weight", DType.Q8_0, 2048, 248320);
        Add("output_norm.weight", DType.F32, 2048);
        for (int i = 0; i < 40; i++)
        {
            string p = $"blk.{i}.";
            Add(p + "attn_norm.weight", DType.F32, 2048);
            Add(p + "post_attention_norm.weight", DType.F32, 2048);
            Add(p + "ffn_gate_inp.weight", DType.F32, 2048, 256);
            Add(p + "ffn_gate_inp_shexp.weight", DType.F32, 2048);
            Add(p + "ffn_down_exps.weight", i is 1 or 34 or 38 or 39 ? DType.Q6_K : DType.Q5_K, 512, 2048, 256);
            Add(p + "ffn_down_shexp.weight", DType.Q8_0, 512, 2048);
            foreach (string key in new[] { "gate", "up" })
            {
                Add(p + $"ffn_{key}_exps.weight", i == 1 ? DType.Q5_K : DType.Q4_K, 2048, 512, 256);
                Add(p + $"ffn_{key}_shexp.weight", DType.Q8_0, 2048, 512);
            }
            if (i % 4 == 3)
            {
                Add(p + "attn_q.weight", DType.Q8_0, 2048, 8192);
                Add(p + "attn_k.weight", DType.Q8_0, 2048, 512);
                Add(p + "attn_v.weight", DType.Q8_0, 2048, 512);
                Add(p + "attn_output.weight", DType.Q8_0, 4096, 2048);
                Add(p + "attn_q_norm.weight", DType.F32, 256);
                Add(p + "attn_k_norm.weight", DType.F32, 256);
                continue;
            }
            Add(p + "attn_qkv.weight", DType.Q8_0, 2048, 8192);
            Add(p + "attn_gate.weight", DType.Q8_0, 2048, 4096);
            Add(p + "ssm_a", DType.F32, 32);
            Add(p + "ssm_alpha.weight", DType.F32, 2048, 32);
            Add(p + "ssm_beta.weight", DType.F32, 2048, 32);
            Add(p + "ssm_conv1d.weight", DType.F32, 4, 8192);
            Add(p + "ssm_dt.bias", DType.F32, 32);
            Add(p + "ssm_norm.weight", DType.F32, 128);
            Add(p + "ssm_out.weight", DType.Q8_0, 4096, 2048);
        }
        Assert.Equal(733, tensors.Count);
        BackendCapabilities caps = new() { Name = "fixture", SupportsQuantized = packed };
        return HybridMemoryProfile.Measure(tensors, caps, true, 30 * (4096 * 128 + 3 * 8192) * 4, 10 * 4096, 10 * 4096, 8192)
            with { Routing = (256, 8) };
    }
}
