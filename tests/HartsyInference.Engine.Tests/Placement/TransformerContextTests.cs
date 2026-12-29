using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Generic GGUF requests on the fixed-cache pipeline, including changes after a model has loaded.</summary>
public sealed class TransformerContextTests
{
    private const long GiB = 1L << 30;
    private const long Row = 1L << 16;
    private const long Scratch = 1024;
    private const long Reserve = TextPlacementPlanner.ReserveBytes;
    private const int Prompt = 8;
    private const long Before = 8192 * Row + Prompt * Scratch;
    private static TextRequest Request => new() { Messages = [], MaxTokens = 8, PrefixCacheCapacityHint = 65536, PrefixCacheKey = "prefix" };
    private static TextPlacement Loaded => new(TextPlacementMode.Gpu, true, ["cuda:0"], 0, 4 * GiB + Before + Reserve, 12 * GiB, "cold")
    {
        ContextTokens = 8192,
        Transformer = new TransformerContext(131072, 4, 8192, Row, Scratch, Prompt * Scratch),
        DeviceBudgets = [new("cuda:0", 4 * GiB + Before + Reserve, 12 * GiB, Reserve)],
    };

    [Fact]
    public void Qwen3ToolRoundFitsAfterReleasingOnlyRedundantWeightsAndRecheckingLiveRoom()
    {
        const int prompt = 10218, reply = 2048;
        const long free = 511299L * (1L << 20) / 100;
        List<TextTensorInfo> tensors = [];
        for (int i = 0; i < 36; i++)
        {
            tensors.Add(new($"blk.{i}.ffn_gate.weight", DType.Q4_K, 9728 * 2560));
            tensors.Add(new($"blk.{i}.ffn_up.weight", DType.Q4_K, 9728 * 2560));
            tensors.Add(new($"blk.{i}.attn_q.weight", DType.Q4_K, 4096 * 2560));
            tensors.Add(new($"blk.{i}.attn_k.weight", DType.Q4_K, 1024 * 2560));
            tensors.Add(new($"blk.{i}.attn_v.weight", i % 2 == 0 ? DType.Q4_K : DType.Q6_K, 1024 * 2560));
        }
        TextPlacementDemand Header(bool redundant) => TextPlacementDemandReader.FromHeader(tensors, key => key switch
        {
            "block_count" => 36, "embedding_length" => 2560, "feed_forward_length" => 9728,
            "attention.head_count" => 32, "attention.head_count_kv" => 8, "attention.key_length" => 128,
            "attention.value_length" => 128, _ => null,
        }, 8192, redundant, kvF16: true, architecture: "qwen3");
        TextPlacementDemand demand = Header(true);
        long optional = demand.DenseBytes - Header(false).DenseBytes;
        Assert.Equal(144L << 10, demand.KvBytesPerToken);
        Assert.Equal(232L << 10, demand.PrefillBytesPerToken);
        TextPlacement loaded = TextPlacementPlanner.Plan(demand, [new("cuda:0", 10 * GiB)], null, TextPlacementMode.Auto) with
        {
            Transformer = new TransformerContext(40960, 36, 8192, demand.KvBytesPerToken, demand.PrefillBytesPerToken, demand.PrefillBytes),
        };
        Assert.True(loaded.Feasible, loaded.Reason);
        TextRequest work = new() { Messages = [], MaxTokens = reply, PrefixCacheKey = "conversation" };
        DeviceMemoryUsage before = new(free, 12 * GiB, 0, 0, demand.DenseBytes, 0);
        TextPlacement Assess(TextPlacement model, DeviceMemoryUsage usage, long commit = 8 * GiB) =>
            TextService.ForecastTransformerRun(model, work, prompt, 0, [TextService.UsableDeviceBytes(usage)], commit,
                retainedBytes: GiB, usage: [usage], prefixHeadroom: 256, prefixLimit: 1536L << 20);

        TextPlacement refused = Assess(loaded, before);
        Assert.False(refused.Feasible);
        Assert.Contains("Prefill on cuda:0", refused.Reason);
        Assert.Equal(5576L * (1L << 20) + 65536, refused.RequiredBytes);
        Assert.Equal(free, refused.AvailableBytes);
        Assert.True(optional > refused.RequiredBytes - free);
        (TextPlacement smaller, DeviceMemoryUsage provisional) = TextService.WithoutProjectionSplits(loaded, before, optional)!.Value;
        Assert.Equal(loaded.RequiredBytes - optional, smaller.RequiredBytes);
        Assert.Equal(smaller.RequiredBytes, Assert.Single(smaller.DeviceBudgets!).RequiredBytes);
        Assert.Equal(Header(false).DenseBytes, provisional.WeightBytes);
        TextPlacement preview = Assess(smaller, provisional);
        Assert.True(preview.Feasible, preview.Reason);
        Assert.Equal(prompt + reply + 1, preview.ContextTokens);
        Assert.Equal(refused.RequiredBytes, preview.RequiredBytes);
        Assert.False(Assess(smaller, provisional, 0).Feasible);
        Assert.False(Assess(smaller, provisional with { FreeBytes = preview.RequiredBytes - 1 }).Feasible);
        Assert.True(Assess(smaller, provisional with { FreeBytes = preview.RequiredBytes }).Feasible);
        Assert.Null(TextService.WithoutProjectionSplits(loaded, before, 0));
        Assert.Null(TextService.WithoutProjectionSplits(loaded, before with { FreeBytes = -1 }, optional));
        Assert.Null(TextService.WithoutProjectionSplits(loaded, before with { WeightBytes = optional - 1 }, optional));
    }

    [Fact]
    public void ProjectionCleanupRequiresAnIdleUnpinnedAutoSlotAndKnownDevicePressure()
    {
        TextDeviceSlot slot = new() { AutomaticProjectionSplits = true, PreloadRedundantWeightSplitsApplied = true };
        TextRequest auto = Request with { Placement = "auto" };
        TextPlacement shortfall = Loaded with { Feasible = false, AvailableBytes = Loaded.RequiredBytes - 1 };
        bool CanTrim(TextRequest request) => TextService.CanTrimProjectionSplits(slot, request, shortfall);
        Assert.False(CanTrim(auto));
        Assert.True(slot.Lock.Wait(0));
        try
        {
            Assert.True(CanTrim(auto));
            Assert.False(CanTrim(auto with { Placement = "gpu" }));
            Assert.False(CanTrim(auto with { PreloadRedundantWeightSplits = true }));
            Assert.False(CanTrim(auto with { PreloadRedundantWeightSplits = false }));
            Assert.False(CanTrim(auto with { AlwaysFreeMemory = false }));
            Assert.False(CanTrim(auto with { Memory = new MemoryPolicy { Retention = "keep" } }));
            Assert.False(CanTrim(auto with { Memory = new MemoryPolicy { AllowFallback = false } }));
            Assert.False(TextService.CanTrimProjectionSplits(slot, auto, Loaded));
            Assert.False(TextService.CanTrimProjectionSplits(slot, auto, shortfall with { TelemetryMissing = true }));
            Assert.False(TextService.CanTrimProjectionSplits(slot, auto, shortfall with { AssumedContext = true }));
            Assert.False(TextService.CanTrimProjectionSplits(slot, auto, shortfall with { AvailableBytes = Loaded.RequiredBytes }));
            Assert.False(TextService.CanTrimProjectionSplits(slot, auto, shortfall with { Mode = TextPlacementMode.Offload }));
            slot.EnterLease();
            try
            {
                Assert.False(CanTrim(auto));
            }
            finally
            {
                slot.ExitLease();
            }
            slot.AutomaticProjectionSplits = false;
            Assert.False(CanTrim(auto));
            slot.AutomaticProjectionSplits = true;
            slot.KeepUntilUnload = true;
            Assert.False(CanTrim(auto));
        }
        finally
        {
            slot.Lock.Release();
        }
    }

    [Fact]
    public void CapacityMatchesTeacherForcingExtraRowAndFreshPrefixAllocation()
    {
        TextRequest forced = Request with { ForcedTokenIds = new int[9000], PrefixCacheCapacityHint = null };
        Assert.Equal(9009, TransformerContext.Capacity(forced, Prompt, 65536, 0));
        Assert.Equal(65536, TransformerContext.Capacity(Request, Prompt, 65536, 0));
        Assert.Equal(17, TransformerContext.Capacity(Request with { PrefixCacheCapacityHint = null }, Prompt, 65536, 0));
        Assert.Throws<ArgumentException>(() => TransformerContext.Capacity(forced, Prompt, 8192, 0));
        Assert.Throws<ArgumentException>(() => TransformerContext.Capacity(Request, Prompt, 65536, 8192));
        Assert.False(TextService.ScheduledRouteAllowed(Request with { PrefixCacheKey = null }, false));
    }

    [Fact]
    public void WarmHintReservesActualRowsAndPromptScratchWithoutPayingAgainForWeights()
    {
        long kvAndScratch = 65536 * Row + Prompt * Scratch;
        long need = kvAndScratch + Reserve;
        TextPlacement Forecast(long? free, long? commit) =>
            TextService.ForecastTransformerRun(Loaded, Request, Prompt, 0, [free], commit);
        TextPlacement fit = Forecast(need, kvAndScratch);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(65536, fit.ContextTokens);
        Assert.Equal(need, fit.RequiredBytes);
        Assert.Equal(kvAndScratch, fit.CommitBytes);
        Assert.Contains("cuda:0", Forecast(need - 1, null).Reason);
        Assert.Contains("host commit", Forecast(need, kvAndScratch - 1).Reason);
        Assert.True(Forecast(null, null).TelemetryMissing);
        Assert.False(Forecast(0, null).TelemetryMissing);
    }

    [Fact]
    public void WarmShortRequestReplacesColdContextAndOldReservesBeforeCheckingCaps()
    {
        TextPlacement loaded = Loaded with
        {
            HostRequiredBytes = 10 * GiB,
            AdmissionPolicy = new MemoryPolicy { RamReserve = "2GiB" },
        };
        MemoryPolicy policy = new() { RamReserve = "1GiB", RamLimit = "9GiB", VramReserve = "2GiB", VramLimit = "6400MiB" };
        TextRequest request = Request with { RawTokenIds = new int[Prompt], Memory = policy, PrefixCacheCapacityHint = null };
        // The old context with today's reserve needs over 6.5 GiB. The short request needs just over 6 GiB.
        long run = 17 * Row + Prompt * Scratch;
        TextService.ValidateReuse(loaded, policy, request);
        Assert.False(TextService.ScheduledRouteAllowed(request, false));
        TextPlacement fit = TextService.ForecastTransformerRun(loaded, request, Prompt, 0, [2 * GiB + run], run, host: GiB);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(2 * GiB + run, fit.RequiredBytes);
        Assert.Equal(GiB, fit.HostRequiredBytes);
        Assert.Equal(8192, loaded.ContextTokens);

        TextPlacement shortByOne = TextService.ForecastTransformerRun(loaded, request, Prompt, 0, [2 * GiB + run - 1], run, host: GiB);
        Assert.False(shortByOne.Feasible);
        Assert.Contains("cuda:0", shortByOne.Reason);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy, request with { Placement = "offload" }));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy, new TextRequest { Messages = [] }));
    }

    [Fact]
    public void WarmLargerRamReserveMustFitBothTheCapAndLiveRoom()
    {
        TextPlacement loaded = Loaded with { HostRequiredBytes = 8 * GiB };
        MemoryPolicy policy = new() { RamLimit = "9GiB", RamReserve = "2GiB" };
        TextPlacement Forecast(string cap, long? host)
        {
            MemoryPolicy memory = policy with { RamLimit = cap };
            TextRequest request = Request with { Memory = memory };
            TextService.ValidateReuse(loaded, memory, request);
            return TextService.ForecastTransformerRun(loaded, request, Prompt, 0, [8 * GiB], null, host: host);
        }
        Assert.Contains("RAM limit", Forecast("9GiB", 8 * GiB).Reason);
        Assert.True(Forecast("10GiB", 2 * GiB).Feasible);
        Assert.Contains("host RAM", Forecast("10GiB", 2 * GiB - 1).Reason);
        Assert.True(Forecast("10GiB", null).TelemetryMissing);
    }

    [Fact]
    public void GroupedFallbackBudgetIncludesThreeProjectionMatricesAndPermutedRows()
    {
        const long hidden = 4096, inter = 14336, experts = 128;
        RoutedExpertWindow window = new(4 * GiB, GiB, experts, 2)
        {
            LargestStackElements = experts * hidden * inter, Hidden = hidden,
        };
        Assert.Equal(0, window.GroupedWorkspace(16));
        Assert.Equal(3 * hidden * inter * 2 + 17 * 2 * (hidden * 6 + 4), window.GroupedWorkspace(17));
        Assert.Equal(GiB / experts, window.UploadBytes(16, true));
        Assert.Equal(GiB * 34 / experts, window.UploadBytes(17, true));
    }

    [Fact]
    public void RoutedHeaderUsesTheLargestPhysicalLayerAndBoundsDistinctMisses()
    {
        TextTensorInfo[] tensors =
        [
            new("blk.0.ffn_gate_exps.weight", DType.F32, 512),
            new("blk.0.ffn_down_exps.weight", DType.F32, 256),
            new("blk.1.ffn_gate_exps.weight", DType.F32, 256),
            new("blk.1.ffn_down_exps.weight", DType.F32, 256),
            new("blk.0.ffn_gate_shexp.weight", DType.F32, 4096),
        ];
        TextPlacementDemand demand = TextPlacementDemandReader.FromHeader(tensors, key => key switch
        {
            "block_count" => 2, "expert_count" => 128, "expert_used_count" => 2, "embedding_length" => 256, _ => null,
        }, 8192, false, false, "llama");
        RoutedExpertWindow window = demand.ExpertWindow;
        Assert.Equal(5120, window.TotalBytes);
        Assert.Equal(3072, window.LargestExpertLayer);
        Assert.Equal(48, window.RoutedBytes(1));
        Assert.Equal(0, window.UploadBytes(1, true));
        Assert.Equal(24, window.UploadBytes(1, false));
        Assert.Equal(1536, window.UploadBytes(32, true));
        Assert.Equal(3072, window.UploadBytes(128, true));
        Assert.Equal(120, window.UploadBytes(128, true, 5000));
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(32, 512)]
    [InlineData(512, 1024)]
    public void WarmOffloadReplacesTheColdUploadWindowWithTheNewPromptsWindow(int prompt, long uploadMiB)
    {
        TextPlacement loaded = Loaded with
        {
            Mode = TextPlacementMode.Offload, CpuExperts = true, ExpertBudgetBytes = GiB, ExpertUploadBytes = GiB,
            Transformer = Loaded.Transformer!.Value with { ExpertWindow = new RoutedExpertWindow(4 * GiB, GiB, 128, 2) },
            DeviceBudgets = [new("cuda:0", 5 * GiB + Before + Reserve, 12 * GiB, Reserve)],
        };
        long upload = uploadMiB << 20;
        long run = 65536 * Row + prompt * Scratch + upload;
        long total = 4 * GiB + run + Reserve;
        TextRequest request = Request with
        {
            Memory = new MemoryPolicy { VramLimit = total.ToString(System.Globalization.CultureInfo.InvariantCulture) },
        };
        TextPlacement Forecast(long available) =>
            TextService.ForecastTransformerRun(loaded, request, prompt, 0, [available], run);
        TextPlacement fit = Forecast(run + Reserve);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(upload, fit.ExpertUploadBytes);
        Assert.Equal(run, fit.CommitBytes);
        Assert.False(Forecast(run + Reserve - 1).Feasible);
    }

    [Fact]
    public void LazyCopiesUseOnlySpareRoomAtLoadAndOnlyUnfilledBytesAtRuntime()
    {
        TextPlacement loaded = Loaded with
        {
            Mode = TextPlacementMode.Offload, CpuExperts = true, ExpertBudgetBytes = GiB,
            HostRequiredBytes = 8 * GiB, HostAvailableBytes = 10 * GiB, CommitBytes = 20 * GiB, CommitAvailableBytes = 21 * GiB,
        };
        Assert.Equal(GiB, TextService.TransformerCopyBudget(loaded, 4 * GiB));
        Assert.Equal(2 * GiB, TextService.TransformerCopyBudget(loaded with { CommitAvailableBytes = null }, 4 * GiB));
        Assert.Equal(0, TextService.TransformerCopyBudget(loaded with { ExpertHostBudgetBytes = 0 }, 4 * GiB));
        loaded = loaded with { ExpertHostBudgetBytes = GiB };
        long run = 65536 * Row + Prompt * Scratch;
        TextPlacement Forecast(string limit, long host, long commit)
        {
            MemoryPolicy policy = new() { RamLimit = limit, PinnedRamLimit = "1GiB" };
            TextRequest request = Request with { Memory = policy };
            TextService.ValidateReuse(loaded, policy, request);
            return TextService.ForecastTransformerRun(loaded, request, Prompt, 0, [8 * GiB], commit, host: host, copiesHeld: GiB / 2);
        }
        TextPlacement fit = Forecast("9GiB", GiB / 2, run + GiB / 2);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(GiB / 2, fit.HostRequiredBytes);
        Assert.Equal(run + GiB / 2, fit.CommitBytes);
        Assert.Contains("RAM limit", Forecast("8GiB", GiB, run + GiB).Reason);
        Assert.Contains("host RAM", Forecast("9GiB", GiB / 2 - 1, run + GiB).Reason);
        Assert.Contains("host commit", Forecast("9GiB", GiB, run + GiB / 2 - 1).Reason);
    }

    [Fact]
    public void DefaultWarmPreviewAccountsForRetainedBuffersWithoutInventingPromptTokens()
    {
        MemoryPolicy policy = new() { VramLimit = "7GiB" };
        TextRequest preview = new() { Messages = [], Memory = policy };
        TextService.ValidateReuse(Loaded, policy, preview);
        TextPlacement plan = TextService.ForecastTransformerRun(Loaded, preview, 0, 0, [8 * GiB], null, retainedBytes: GiB, assumed: true);
        Assert.False(plan.Feasible);
        Assert.Contains("VRAM limit", plan.Reason);
        Assert.True(plan.AssumedContext);
        Assert.Null(plan.PromptTokens);
        Assert.Null(plan.MaxNewTokens);
        Assert.Equal(Before + Reserve, plan.RequiredBytes);
    }

    [Fact]
    public void DrainedSchedulerCountsAgainstWarmLimitButNotLiveFreeMemory()
    {
        using PagedKvPool pool = new(4, 2, [8, 16, 8, 16], 32, 64);
        TextDeviceSlot slot = new() { SchedulerPool = pool };
        Assert.Equal(0, slot.RetainedKvBytes);
        int page = pool.AllocatePage();
        CpuBackend backend = new();
        pool.Prepare(backend, 0);
        pool.Prepare(backend, 1);
        pool.FreePage(page);
        Assert.Equal(pool.MaxPages, pool.FreePageCount);
        // Two layers grew to five pages each. The other two have no buffers.
        const long held = 2L * sizeof(float) * 2 * (8 + 16) * 32 * 5;
        Assert.Equal(held, slot.RetainedKvBytes);

        const long run = 65536 * Row + Prompt * Scratch;
        const long cap = 4 * GiB + run + Reserve + held;
        TextPlacement Forecast(long limit)
        {
            TextRequest request = Request with { Memory = new MemoryPolicy { VramLimit = limit.ToString(System.Globalization.CultureInfo.InvariantCulture) } };
            return TextService.ForecastTransformerRun(Loaded, request, Prompt, 0, [run + Reserve], run, retainedBytes: slot.RetainedKvBytes);
        }

        Assert.True(Forecast(cap).Feasible);
        TextPlacement shortByOne = Forecast(cap - 1);
        Assert.False(shortByOne.Feasible);
        Assert.Contains("VRAM limit", shortByOne.Reason);
        Assert.Equal(run + Reserve, shortByOne.RequiredBytes);
        Assert.Equal(run, shortByOne.CommitBytes);
    }

    [Fact]
    public void WarmTeacherForcingEnforcesTheRealCompletionAndConfiguredContext()
    {
        TextRequest request = Request with { ForcedTokenIds = new int[12000], PrefixCacheCapacityHint = null, MaxTokens = 1 };
        TextPlacement plan = TextService.ForecastTransformerRun(Loaded, request, Prompt, 0, [8 * GiB], null);
        Assert.Equal(12000, plan.MaxNewTokens);
        Assert.Equal(12009, plan.ContextTokens);
        Assert.Equal(12009 * Row + Prompt * Scratch + Reserve, plan.RequiredBytes);
        Assert.Throws<ArgumentException>(() => TextService.ForecastTransformerRun(Loaded, request, Prompt, 8192, [8 * GiB], null));
    }

    [Fact]
    public void WarmSplitChargesTheRealLayerCutsAndChecksTheLimitAgainstResidentWeights()
    {
        TextPlacement split = Loaded with
        {
            Mode = TextPlacementMode.Split,
            Devices = ["cuda:0", "cuda:1"],
            Stages = [new("cuda:0", 0, 1), new("cuda:1", 1, 4)],
            DeviceBudgets =
            [
                new("cuda:0", GiB + Reserve + 8192 * Row / 4 + Prompt * Scratch, 12 * GiB, Reserve),
                new("cuda:1", 3 * GiB + Reserve + 8192 * Row * 3 / 4 + Prompt * Scratch, 12 * GiB, Reserve),
            ],
        };
        long small = GiB + Reserve + Prompt * Scratch;
        long large = 3 * GiB + Reserve + Prompt * Scratch;
        TextPlacement fit = TextService.ForecastTransformerRun(split, Request, Prompt, 0, [small, large], null);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(small, fit.DeviceBudgets![0].RequiredBytes);
        Assert.Equal(large, fit.DeviceBudgets[1].RequiredBytes);
        TextPlacement oneShort = TextService.ForecastTransformerRun(split, Request, Prompt, 0, [small + GiB, large - 1], null);
        Assert.False(oneShort.Feasible);
        Assert.Contains("cuda:1", oneShort.Reason);
        TextRequest capped = Request with { Memory = new MemoryPolicy { VramLimit = "7GiB" } };
        TextPlacement cap = TextService.ForecastTransformerRun(split, capped, Prompt, 0, [small, large], null);
        Assert.False(cap.Feasible);
        Assert.Contains("VRAM limit", cap.Reason);
    }
}
