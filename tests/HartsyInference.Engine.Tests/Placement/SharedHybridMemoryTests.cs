using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Transformer;
using HartsyInference.Vulkan;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>The driver heap and the host allocations of an integrated GPU draw on the same RAM.</summary>
public sealed class SharedHybridMemoryTests
{
    private const long GiB = 1L << 30;
    private const long Reserve = TextPlacementPlanner.ReserveBytes;
    private const long HostRow = 32;
    private const long DeviceRow = 8;
    private const long Scratch = 16;
    private const int Built = 8192;

    private static HybridMemoryProfile Profile => new(4 * GiB, 3 * GiB, 2 * GiB + HostRow * Built,
        GiB / 4, 3 * GiB, GiB - GiB / 4, DeviceRow, HostRow, 0, 0) { Growth = (Built, 0) };

    private static TextPlacement Cold(HybridMemoryProfile facts, long? host, long? commit = null,
        MemoryPolicy? policy = null, bool shared = true, long device = 12 * GiB, int rows = Built, int prompt = 128) =>
        TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, rows, Scratch), facts,
            [new TextPlacementDevice("vulkan:0", device) { SharesHostMemory = shared }],
            TextPlacementMode.Gpu, policy ?? new MemoryPolicy(), host, commit, prompt);

    private static TextPlacement Warm(TextPlacement loaded, long? host, MemoryPolicy? policy = null, long? commit = null,
        int current = Built, int prompt = 128, int reply = 32, bool populated = true) =>
        TextService.ForecastHybridRun(loaded, policy ?? new MemoryPolicy(), prompt, reply, Built, 32768, current,
            false, populated, false, host, commit, 12 * GiB);

    [Theory]
    [InlineData(VkPhysicalDeviceType.IntegratedGpu, true)]
    [InlineData(VkPhysicalDeviceType.Cpu, true)]
    [InlineData(VkPhysicalDeviceType.DiscreteGpu, false)]
    public void SharedPoolUsesThePhysicalDeviceType(VkPhysicalDeviceType type, bool expected)
    {
        Assert.Equal(expected, TextPlacementProbe.VulkanDevice("vulkan:2", 4 * GiB, type).SharesHostMemory);
    }

    [Fact]
    public void MissingDriverExtensionLabelsTheAllocatorEstimateWithoutInventingFreeSpace()
    {
        TextPlacement fit = Cold(Profile, 12 * GiB);
        Assert.Same(fit, TextPlacementProbe.WithVulkanTelemetry(fit, estimated: false));
        TextPlacement estimate = TextPlacementProbe.WithVulkanTelemetry(fit, estimated: true);
        Assert.True(estimate.DeviceBudgetEstimated);
        Assert.Contains("VK_EXT_memory_budget", estimate.Reason);
        Assert.Equal(fit.AvailableBytes, estimate.AvailableBytes);
        Assert.False(TextPlacementProbe.WithVulkanTelemetry(Cold(Profile, 12 * GiB, device: 0), estimated: true).Feasible);
    }

    [Fact]
    public void HostCacheCreditCountsOnlyMaterializedRows()
    {
        using FixedKvCache cache = new(4, 1, 2, 8, 32, DType.F16);
        Assert.Equal(0, TextService.OwnedKvHostBytes(cache));
        cache.KeyPrefix(3).AsSpan<Half>().Clear();
        Assert.Equal(1024, TextService.OwnedKvHostBytes(cache));
        cache.ValuePrefix(3).AsSpan<Half>().Clear();
        Assert.Equal(2048, TextService.OwnedKvHostBytes(cache));
        cache.Reset();
        Assert.Equal(2048, TextService.OwnedKvHostBytes(cache));
        cache.Dispose();
        Assert.Throws<ObjectDisposedException>(() => TextService.OwnedKvHostBytes(cache));
    }

    [Fact]
    public void ADeviceOnlyCacheCannotBuyFreeHostRows()
    {
        TextPlacement loaded = Cold(Profile, 10 * GiB);
        long growth = 128 * Scratch * 2 + Built * HostRow;
        TextPlacement run = TextService.ForecastHybridRun(loaded, new(), 128, 32, Built, 32768, Built, false,
            true, false, Reserve + growth, growth, 12 * GiB, ownedKvHostBytes: 0);
        Assert.True(run.Feasible, run.Reason);
        Assert.Equal(Reserve + growth, run.HostRequiredBytes);
        Assert.Equal(growth, run.CommitBytes);
    }

    [Fact]
    public void SeparateHeapAndHostChecksCannotSpendTheSamePhysicalBytesTwice()
    {
        long required = 6 * GiB + Built * (HostRow + DeviceRow) + 2 * 128 * Scratch + Reserve;
        TextPlacement fits = Cold(Profile, required, required);
        Assert.True(fits.Feasible, fits.Reason);
        Assert.True(fits.SharesHostMemory);
        Assert.Equal(required, fits.HostRequiredBytes);
        Assert.Equal(required, fits.CommitBytes);
        Assert.Equal(4 * GiB + DeviceRow * Built + 128 * Scratch + Reserve, fits.RequiredBytes);
        Assert.Equal("prefill", fits.HostPeakPhase);
        TextPlacement refused = Cold(Profile, required - 1);
        Assert.False(refused.Feasible);
        Assert.Contains("shared", refused.Reason);
        Assert.Contains("1 B", refused.Reason);
        Assert.True(Cold(Profile, 4 * GiB, shared: false).Feasible);
        Assert.False(Cold(Profile, required, required - 1).Feasible);
        Assert.False(Cold(Profile, required, device: fits.RequiredBytes - 1).Feasible);
        Assert.True(Cold(Profile, null).TelemetryMissing);
        Assert.False(Cold(Profile, 0).TelemetryMissing);
    }

    [Fact]
    public void ConversionEndsBeforeDeviceCopiesAndFileBackingDoesNotConsumeCommit()
    {
        MemoryPolicy policy = new() { RamReserve = "1GiB", VramReserve = "2GiB", StorageOffload = "off" };
        TextPlacement plan = Cold(Profile with { Conversion = 9 * GiB }, 14 * GiB, 10 * GiB, policy);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal("conversion", plan.HostPeakPhase);
        Assert.Equal(14 * GiB, plan.HostRequiredBytes);
        Assert.Equal(10 * GiB, plan.CommitBytes);
        TextPlacement run = Cold(Profile, 14 * GiB, policy: policy);
        Assert.Equal(12 * GiB + Built * (HostRow + DeviceRow) + 2 * 128 * Scratch, run.HostRequiredBytes);
        Assert.False(Cold(Profile, 14 * GiB, policy: policy with { RamLimit = "12GiB" }).Feasible);
    }

    [Fact]
    public void EagerProjectorSplitOverlapsTheUploadedTrunkButNoKvOrCasts()
    {
        HybridMemoryProfile tower = Profile with
        {
            Conversion = 5 * GiB, ProjectorLoad = 5 * GiB,
            WeightCasts = new WeightCastProfile([], GiB, GiB),
        };
        long peak = 5 * GiB + tower.DeviceWeights + tower.Experts + Reserve;
        TextPlacement fit = Cold(tower, peak, peak);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.True(fit.CacheWeightCasts);
        Assert.Equal("vision load", fit.HostPeakPhase);
        Assert.Equal(peak, fit.HostRequiredBytes);
        Assert.False(Cold(tower, peak - 1).Feasible);
        Assert.False(Cold(tower, peak, peak - 1).Feasible);
        Assert.False(Cold(tower, 12 * GiB, peak - 1, shared: false).Feasible);
    }

    [Fact]
    public void OnlyTheCopiesThatFitBothTheHeapAndTheSharedPoolCanBeRetained()
    {
        HybridMemoryProfile casts = Profile with { WeightCasts = new WeightCastProfile([], GiB, GiB) };
        TextPlacement original = Cold(Profile, 12 * GiB);
        long minimum = original.HostRequiredBytes!.Value;
        TextPlacement cached = Cold(casts, minimum + GiB);
        Assert.True(cached.Feasible, cached.Reason);
        Assert.True(cached.CacheWeightCasts);
        Assert.Equal(minimum + GiB, cached.HostRequiredBytes);
        Assert.Equal(GiB + original.RequiredBytes, cached.RequiredBytes);
        Assert.Equal(GiB, Assert.Single(cached.DeviceBudgets!).WeightCastBytes);
        TextPlacement tight = Cold(casts, minimum + GiB - 1);
        Assert.True(tight.Feasible, tight.Reason);
        Assert.False(tight.CacheWeightCasts);
        Assert.Equal(minimum, tight.HostRequiredBytes);
        Assert.Contains("on demand", tight.Reason);
        using IBackend backend = DispatchProxy.Create<IBackend, HybridExpertPrefetchTests.UploadBackend>();
        TextDeviceSlot slot = new() { Backend = backend };
        Assert.True(backend.CacheWeightCasts);
        TextService.ApplySingleDeviceCasts(slot, backend, new() { Messages = [] }, tight);
        Assert.False(backend.CacheWeightCasts);
        Assert.False(slot.CacheWeightCastsApplied);
        TextService.ApplySingleDeviceCasts(slot, backend, new() { Messages = [] }, cached);
        Assert.True(backend.CacheWeightCasts);
        Assert.True(slot.CacheWeightCastsApplied);
        Assert.False(Cold(casts, 12 * GiB, device: cached.RequiredBytes - 1).CacheWeightCasts);
        TextPlacement forced = TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, Built, Scratch), casts,
            [new TextPlacementDevice("vulkan:0", 12 * GiB) { SharesHostMemory = true }], TextPlacementMode.Gpu,
            new(), minimum, null, 128, cacheWeightCasts: true);
        Assert.False(forced.Feasible);
        TextPlacement warm = TextService.ForecastHybridRun(cached, new(), 128, 32, Built, 32768, Built, false, true,
            false, 12 * GiB, null, 12 * GiB, castsHeld: GiB / 4);
        Assert.True(warm.Feasible, warm.Reason);
        Assert.Equal(Reserve + 2 * 128 * Scratch + 3 * GiB / 4, warm.HostRequiredBytes);
        Assert.False(Warm(cached, Reserve + 2 * 128 * Scratch).CacheWeightCasts);
    }

    [Fact]
    public void SwitchingPreservesTheOldSlotWhenNoAmountOfEvictionCanSatisfyTheLimit()
    {
        TextPlacement shortage = Cold(Profile, 1);
        Assert.False(shortage.Feasible);
        TextService.CheckVulkanSwitch(shortage, new());
        MemoryPolicy cap = new() { RamLimit = "1GiB" };
        TextPlacement refused = Cold(Profile, 12 * GiB, policy: cap);
        Assert.Equal(refused.Reason, Assert.Throws<HartsyInferenceException>(() => TextService.CheckVulkanSwitch(refused, cap)).Message);
        MemoryPolicy heap = new() { VramLimit = "1GiB" };
        TextPlacement tooLarge = Cold(Profile, 12 * GiB, policy: heap);
        Assert.Throws<HartsyInferenceException>(() => TextService.CheckVulkanSwitch(tooLarge, heap));
    }

    [Fact]
    public void PerCallCastsAndExtraHeadroomAreIncludedInBothBudgetsOnce()
    {
        HybridMemoryProfile casts = Profile with
        {
            WeightCasts = new WeightCastProfile([], 0, 3 * GiB) { LargestAlwaysTransient = 3 * GiB },
        };
        MemoryPolicy policy = new() { VramReserve = "2GiB" };
        TextPlacement plan = Cold(casts, 12 * GiB, policy: policy);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(2 * GiB, Assert.Single(plan.DeviceBudgets!).ReserveBytes);
        Assert.Equal(6 * GiB + DeviceRow * Built + 128 * Scratch + (3 * GiB - Reserve), plan.RequiredBytes);
        Assert.Equal(8 * GiB + (HostRow + DeviceRow) * Built + 2 * 128 * Scratch + (3 * GiB - Reserve), plan.HostRequiredBytes);
        Assert.False(Cold(casts, 12 * GiB, policy: policy, device: plan.RequiredBytes - 1).Feasible);
        TextPlacement warm = Warm(plan, 12 * GiB, policy);
        Assert.Equal(2 * GiB + 2 * 128 * Scratch + (3 * GiB - Reserve), warm.HostRequiredBytes);
    }

    [Fact]
    public void LiveReadingsOnlyNeedGrowthButThePolicyCoversBothResidentCopies()
    {
        TextPlacement loaded = Cold(Profile, 10 * GiB);
        long growth = 2 * 128 * Scratch;
        long total = loaded.HostRequiredBytes!.Value;
        TextPlacement warm = Warm(loaded, Reserve + growth, new MemoryPolicy { RamLimit = total.ToString() }, growth);
        Assert.True(warm.Feasible, warm.Reason);
        Assert.Equal(Reserve + growth, warm.HostRequiredBytes);
        Assert.Equal(growth, warm.CommitBytes);
        Assert.Equal(Reserve + 128 * Scratch, warm.RequiredBytes);
        Assert.False(Warm(loaded, Reserve + growth - 1).Feasible);
        Assert.False(Warm(loaded, 10 * GiB, new MemoryPolicy { RamLimit = (total - 1).ToString() }).Feasible);
        Assert.False(Warm(loaded, 10 * GiB, commit: growth - 1).Feasible);
        Assert.Equal(Reserve + growth + 2 * Profile.Recurrent + Built * (HostRow + DeviceRow),
            Warm(loaded, 10 * GiB, populated: false).HostRequiredBytes);
    }

    [Fact]
    public void GrowthAndVisionDoNotCoincideWithPrefillOrWithOneAnother()
    {
        const int prompt = 8100;
        const int reply = 5000;
        (long initial, long capacity, long copied) = HybridMemoryProfile.CacheRows(Built, 32768, prompt, reply);
        HybridMemoryProfile growing = Profile with { Execution = 2 * GiB + HostRow * capacity, Growth = (initial, copied) };
        long expected = 6 * GiB + Reserve + copied * (HostRow + DeviceRow);
        TextPlacement plan = Cold(growing, expected, rows: (int)capacity, prompt: prompt);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal("KV growth", plan.HostPeakPhase);
        Assert.Equal(expected, plan.HostRequiredBytes);
        TextPlacement run = Warm(plan, 10 * GiB, prompt: prompt, reply: reply);
        Assert.Equal(Reserve + (copied - Built) * (HostRow + DeviceRow), run.HostRequiredBytes);
        Assert.Equal("KV growth", run.HostPeakPhase);
        TextPlacement image = plan with { Hybrid = growing with { TowerWorkspace = GiB, TowerDevice = GiB / 2 } };
        TextPlacement next = Warm(image, 3 * GiB, current: (int)capacity);
        Assert.True(next.Feasible, next.Reason);
        Assert.Equal("vision", next.HostPeakPhase);
        Assert.Equal(3 * GiB, next.HostRequiredBytes);
        Assert.Equal(GiB + GiB / 2, next.CommitBytes);
    }
}
