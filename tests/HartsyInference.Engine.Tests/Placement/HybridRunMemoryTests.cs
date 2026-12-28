using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Multimodal;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Additional allocations of a hybrid model whose weights and previous context are already resident.</summary>
public sealed class HybridRunMemoryTests
{
    private const long GiB = 1L << 30;
    private const long Reserve = TextPlacementPlanner.ReserveBytes;

    private static TextPlacement Loaded => new(TextPlacementMode.Gpu, true, ["cuda:0"], 0, 20 * GiB, 24 * GiB, "cold")
    {
        ContextTokens = 8192,
        HybridPrefillBytesPerToken = 16,
        Hybrid = new HybridMemoryProfile(20 * GiB, 3 * GiB, 2 * GiB, 65536, 18 * GiB, 0, 8, 32, 0, 0),
    };

    [Theory]
    [InlineData(256, 256, 64)]
    [InlineData(512, 256, 128)]
    [InlineData(256, 512, 128)]
    [InlineData(1536, 1536, 576)]
    public void ImageAfterTextChargesTheResizedGridAndTowerBeforePrefill(int width, int height, int expected)
    {
        Qwen3VlMemory vision = new(1 << 20, 16, 2, 8, 1024, 4096);
        (int tokens, long workspace) = vision.Project(width, height);
        Assert.Equal(expected, tokens);
        TextPlacement image = Loaded with
        {
            Hybrid = Loaded.Hybrid!.Value with { TowerDevice = vision.Weights, TowerWorkspace = workspace },
        };
        long need = Reserve + vision.Weights + workspace;
        TextPlacement Plan(long free) =>
            TextService.ForecastHybridRun(image, new MemoryPolicy(), tokens + 8, 32, 8192, 32768, 8192, false,
                true, false, GiB, GiB, free);
        TextPlacement fit = Plan(need);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(need, fit.RequiredBytes);
        Assert.Contains("vision", Plan(need - 1).Reason);
    }

    [Fact]
    public void ReusedCacheChargesOnlyTheNewPromptAndHeadroom()
    {
        TextPlacement fit = Forecast(prompt: 128, reply: 32);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(128, fit.PromptTokens);
        Assert.Equal(32, fit.MaxNewTokens);
        Assert.Equal(Reserve + 128 * 16, fit.RequiredBytes);
        Assert.Equal(128L * 16, fit.HostRequiredBytes);
        Assert.Equal(8192, fit.ContextTokens);
        Assert.Equal(fit.RequiredBytes, Assert.Single(fit.DeviceBudgets!).RequiredBytes);
    }

    private static TextPlacement Offloaded => Loaded with
    {
        Mode = TextPlacementMode.Offload,
        ExpertBudgetBytes = 2 * GiB,
        ExpertHostBudgetBytes = GiB,
        Hybrid = Loaded.Hybrid!.Value with { Experts = 4 * GiB, LargestExpertLayer = GiB / 4 },
    };

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    public void LazyExpertGrowthChargesUnfilledDeviceAndPinnedCachesButNoCommitForMappedReads(int gpuGiB, int copyHalfGiB)
    {
        TextService.HybridExpertUsage usage = new(2 * GiB, gpuGiB * GiB, GiB, copyHalfGiB * GiB / 2);
        long gpuGrowth = usage.DeviceLimit - usage.DeviceHeld;
        long copyGrowth = usage.CopyLimit - usage.CopiesHeld;
        long scratch = 128 * 16;
        long host = scratch + copyGrowth + GiB / 4;
        long upload = GiB / 4;
        long gpu = scratch + gpuGrowth + upload + Reserve;
        long commit = 2 * scratch + gpuGrowth + upload + copyGrowth;
        TextPlacement Plan(long ram, long committed, long device) =>
            TextService.ForecastHybridRun(Offloaded, new MemoryPolicy { RamReserve = "0" }, 128, 32, 8192, 32768,
                8192, false, true, false, ram, committed, device, usage);

        TextPlacement fit = Plan(host, commit, gpu);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(gpu, fit.RequiredBytes);
        Assert.Equal(host, fit.HostRequiredBytes);
        Assert.Equal(commit, fit.CommitBytes);
        Assert.Contains("host RAM", Plan(host - 1, commit, gpu).Reason);
        Assert.Contains("host commit", Plan(host, commit - 1, gpu).Reason);
        Assert.Contains("cuda:0", Plan(host, commit, gpu - 1).Reason);
    }

    [Fact]
    public void WarmCopyPeakDoesNotAddTheDisjointGroupedMissUpload()
    {
        HybridMemoryProfile facts = Offloaded.Hybrid!.Value with
        {
            AttentionKvPerToken = 65536, Routing = (256, 8),
        };
        TextPlacement loaded = Offloaded with { Hybrid = facts, CpuExperts = true };
        TextService.HybridExpertUsage usage = new(2 * GiB, 2 * GiB, 0, 0);
        TextPlacement fit = TextService.ForecastHybridRun(loaded, new MemoryPolicy(), 8100, 5000, 8192, 32768,
            8192, false, true, false, 4 * GiB, 4 * GiB, 4 * GiB, usage);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal((12288L + 18432 - 8192) * 65536 + Reserve, fit.RequiredBytes);
        Assert.Equal(0, fit.ExpertUploadBytes);
    }

    [Fact]
    public void VisionWorkspaceAndFutureHostCopiesDoNotOverlapInCommit()
    {
        TextPlacement image = Offloaded with
        {
            Hybrid = Offloaded.Hybrid!.Value with { TowerDevice = GiB / 4, TowerWorkspace = 4 * GiB },
        };
        long commit = 4 * GiB + GiB / 4;
        TextPlacement Plan(long available) =>
            TextService.ForecastHybridRun(image, new MemoryPolicy { RamReserve = "0" }, 128, 32,
                8192, 32768, 8192, false, true, false, 2 * GiB, available, commit + Reserve);
        TextPlacement fit = Plan(commit);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(commit, fit.CommitBytes);
        Assert.Equal(commit + Reserve, fit.RequiredBytes);
        Assert.Contains("vision", Plan(commit - 1).Reason);
    }

    [Theory]
    [InlineData("on")]
    [InlineData("off")]
    public void DisablingStorageRechecksTheReclaimableMappingOnceEvenAfterColdAdmission(string previous)
    {
        TextPlacement loaded = Offloaded with { AdmissionPolicy = new MemoryPolicy { StorageOffload = previous } };
        const long scratch = 128 * 16;
        // Without a cache snapshot allow both caches to grow from empty. The 20 GiB mapping
        // includes the routed window and never consumes system commit.
        long host = 20 * GiB + GiB + scratch;
        long commit = 3 * GiB + GiB / 4 + 2 * scratch;
        TextPlacement Plan(long room, long limit) =>
            TextService.ForecastHybridRun(loaded, new MemoryPolicy
            {
                RamReserve = "0", StorageOffload = "off", RamLimit = limit.ToString(System.Globalization.CultureInfo.InvariantCulture),
            }, 128, 32, 8192, 32768, 8192, false, true, false, room, commit, 4 * GiB);
        long total = host + 2 * GiB;
        TextPlacement fit = Plan(host, total);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(2 * GiB + GiB / 4 + scratch + Reserve, fit.RequiredBytes);
        Assert.Equal(host, fit.HostRequiredBytes);
        Assert.Equal(commit, fit.CommitBytes);
        Assert.Contains("host RAM", Plan(host - 1, total).Reason);
        Assert.Contains("host RAM limit", Plan(host, total - 1).Reason);
    }

    [Fact]
    public void ActualCacheCapsAndOccupancyCountExactlyOnceTowardsPlacementLimits()
    {
        TextService.HybridExpertUsage usage = new(2 * GiB, GiB, GiB / 2, GiB / 4);
        TextPlacement Plan(string hostLimit, string deviceLimit) =>
            TextService.ForecastHybridRun(Offloaded, new MemoryPolicy { RamReserve = "0", RamLimit = hostLimit, VramLimit = deviceLimit },
                128, 32, 8192, 32768, 8192, false, true, false, GiB, 2 * GiB, 4 * GiB, usage);

        TextPlacement fit = Plan("3GiB", "22GiB");
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(GiB / 2 + 128 * 16, fit.HostRequiredBytes);
        Assert.Contains("host RAM limit", Plan("2GiB", "22GiB").Reason);
        Assert.Contains("VRAM limit", Plan("3GiB", "21GiB").Reason);
    }

    [Theory]
    [InlineData(0)]         // Newly constructed cache with lazy descriptors.
    [InlineData(8192 * 32)] // Reset cache whose host tensors are already materialized.
    public void FirstUseReservesDeviceStateAndOnlyMissingHostRows(long liveHost)
    {
        TextPlacement first = TextService.ForecastHybridRun(Loaded, new MemoryPolicy { RamReserve = "0" }, 128, 32,
            8192, 32768, 8192, false, false, false, GiB, GiB, 2 * GiB, ownedKvHostBytes: liveHost);
        Assert.Equal(Reserve + 128 * 16 + 65536 + 8192 * 8, first.RequiredBytes);
        Assert.Equal(65536 + 128L * 16 + 8192 * 32 - liveHost, first.HostRequiredBytes);
        Assert.Equal(first.HostRequiredBytes + first.RequiredBytes - Reserve, first.CommitBytes);
        TextPlacement reset = TextService.ForecastHybridRun(Loaded, new MemoryPolicy { RamReserve = "0" }, 128, 32,
            8192, 32768, 8192, false, false, false, GiB, GiB, 2 * GiB, ownedKvHostBytes: liveHost, ownedRecurrentHostBytes: 65536);
        Assert.Equal(first.HostRequiredBytes - 65536, reset.HostRequiredBytes);
    }

    [Fact]
    public void DecodeGrowthKeepsBothCachesUntilTheCopyCompletes()
    {
        TextPlacement fit = Forecast(prompt: 8100, reply: 5000);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(18432, fit.ContextTokens);
        Assert.Equal("KV growth", fit.HostPeakPhase);
        Assert.Equal((12288L + 18432 - 8192) * 32, fit.HostRequiredBytes);
        Assert.Equal(Reserve + (12288L + 18432 - 8192) * 8, fit.RequiredBytes);

        TextPlacement low = Forecast(prompt: 8100, reply: 5000, device: fit.RequiredBytes - 1);
        Assert.False(low.Feasible);
        Assert.Contains("KV growth", low.Reason);
        Assert.Contains("cuda:0", low.Reason);
        TextPlacement lowCommit = Forecast(prompt: 8100, reply: 5000, commit: fit.CommitBytes - 1);
        Assert.False(lowCommit.Feasible);
        Assert.Contains("host commit", lowCommit.Reason);
    }

    [Fact]
    public void EmptyCacheReplacementCreditsTheReleasedAllocationAndUsesItsActualDtype()
    {
        TextPlacement fit = Forecast(prompt: 9000, reply: 16, nextF16: true);
        Assert.Equal(9216, fit.ContextTokens);
        Assert.Equal(Reserve + 9000 * 16 + 9216 * 4 - 8192 * 8, fit.RequiredBytes);
        Assert.Equal(9000L * 16 + 9216 * 16 - 8192 * 32, fit.HostRequiredBytes);
    }

    [Fact]
    public void CpuStorageBanReservesTheMappingAgainWithoutChargingCommit()
    {
        TextPlacement cpu = Loaded with { Mode = TextPlacementMode.Cpu, Devices = ["cpu"] };
        long scratch = 128 * 16;
        long required = cpu.Hybrid!.Value.Mapped + scratch;
        TextPlacement Run(long free) => TextService.ForecastHybridRun(cpu, new() { StorageOffload = "off", RamReserve = "0" },
            128, 32, 8192, 32768, 8192, false, true, false, free, scratch, null);
        TextPlacement fit = Run(required);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(required, fit.HostRequiredBytes);
        Assert.Equal(scratch, fit.CommitBytes);
        Assert.Contains("host RAM", Run(required - 1).Reason);
    }

    [Fact]
    public void HostOnlyForecastNeedsNoDeviceReadingAndRetainsTheUserLimit()
    {
        TextPlacement cpu = Loaded with { Mode = TextPlacementMode.Cpu, Devices = ["cpu"] };
        TextPlacement ForecastCpu(string cap) =>
            TextService.ForecastHybridRun(cpu, new MemoryPolicy { RamLimit = cap, RamReserve = "0" }, 128, 32, 8192,
                32768, 8192, false, true, false, GiB, GiB, null);
        TextPlacement allowed = ForecastCpu("24GiB");
        Assert.True(allowed.Feasible, allowed.Reason);
        Assert.Equal(128L * 16, allowed.RequiredBytes);
        Assert.Null(allowed.DeviceBudgets);
        TextPlacement refused = ForecastCpu("22GiB");
        Assert.False(refused.Feasible);
        Assert.Contains("Raise the limit", refused.Reason);
    }

    [Fact]
    public void MissingReadingsAndImpossibleRequestsAreDifferent()
    {
        TextPlacement unknown = Forecast(prompt: 5, reply: 8, device: null);
        Assert.True(unknown.TelemetryMissing);
        TextPlacement exhausted = Forecast(prompt: 5, reply: 8, device: 0);
        Assert.False(exhausted.TelemetryMissing);
        Assert.False(exhausted.Feasible);
        TextPlacement tooLong = Forecast(prompt: 32000, reply: 1024);
        Assert.False(tooLong.Feasible);
        Assert.Contains("Limit", tooLong.Reason);
    }

    private static TextPlacement Forecast(int prompt, int reply, bool populated = true, bool nextF16 = false,
        long? device = 2 * GiB, long commit = GiB) =>
        TextService.ForecastHybridRun(Loaded, new MemoryPolicy { RamReserve = "0" }, prompt, reply,
            8192, 32768, 8192, false, populated, nextF16, GiB, commit, device);
}
