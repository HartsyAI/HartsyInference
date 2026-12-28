using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The qwen4exp image tower that loads on the first image (<see cref="Qwen4ImageTower"/>): which device encodes, when the tower stays,
/// and the refusal when no device has room. Device stages are <see cref="DeviceStandIn"/> stand-ins that report a CUDA kind
/// and a fixed memory reading and run the ops on the CPU, so the decisions run on the CPU lane.</summary>
public sealed class Qwen4ImageTowerTests : IDisposable
{
    private const long Mib = 1L << 20, Gib = 1L << 30;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-qwen4-tower-" + Guid.NewGuid().ToString("N"));
    private readonly string _mmproj;

    public Qwen4ImageTowerTests()
    {
        Directory.CreateDirectory(_root);
        _mmproj = Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf");
        Qwen4TextPathTests.WriteTinyMmproj(_mmproj, 64);
    }

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Theory]
    [InlineData(new long[] { 3000, 9000 }, new long[] { 0, 0 }, 2500L, 0, 0L)]       // stage 0 fits: it encodes, even with more free elsewhere
    [InlineData(new long[] { 1000, 3000, 6000 }, new long[] { 0, 0, 0 }, 2500L, 2, 0L)] // stage 0 short: the device with the most free memory
    [InlineData(new long[] { 1000, 2000 }, new long[] { 2000, 2000 }, 2500L, 0, 1500L)] // none fits: stage 0's cache gives the shortfall back
    [InlineData(new long[] { 1000, 2000 }, new long[] { 0, 2000 }, 2500L, 1, 500L)]   // only another device's cache can
    [InlineData(new long[] { 1000, 2000 }, new long[] { 0, 400 }, 2500L, -1, 0L)]     // no device, even after a trim
    public void Choose_PrefersStageZero_ThenFreeMemory_ThenATrim(long[] free, long[] cached, long need, int device, long trim) =>
        Assert.Equal(new Qwen4ImageTower.Choice(device, trim), Qwen4ImageTower.Choose(free, cached, need));

    [Fact]
    public void Keeps_OnlyWithThePlannerReserveFreeBesideTheCacheGrowth()
    {
        Assert.True(Qwen4ImageTower.Keeps(TextPlacementPlanner.ReserveBytes, 0));
        Assert.False(Qwen4ImageTower.Keeps(TextPlacementPlanner.ReserveBytes - 1, 0));
        Assert.False(Qwen4ImageTower.Keeps(TextPlacementPlanner.ReserveBytes + Gib, Gib + 1));
    }

    /// <summary>The tower's device weights are the uploaded tensors at their device size, whichever pool holds them: more than none, and less than
    /// the estimate, which adds the activations.</summary>
    [Fact]
    public void WeightBytes_CountsTheUploadedTensorsOnly()
    {
        using Qwen3VlEncoder encoder = Qwen3VlEncoder.Load(_mmproj);

        (int count, long weights) = Qwen4ImageTower.WeightFootprint(encoder.DeviceWeights);

        Assert.True(count > 0);
        Assert.True(weights > 0);
        Assert.True(weights < Qwen3VlEncoder.EstimateDeviceBytes(_mmproj));
    }

    /// <summary>The tower is not loaded until the first image; on the CPU it encodes there and holds no device memory.</summary>
    [Fact]
    public void FirstImage_LoadsTheTower_OnTheCpu()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(cpu, null)]);
        Assert.False(tower.Loaded);

        Qwen4ImageFeatures features = tower.Encode(Image(), 8, 8);

        Assert.True(tower.Loaded);
        Assert.Equal(64, features.Tokens);
        Assert.Null(tower.ResidentOn);
    }

    /// <summary>Stage 0 lacks room, the second device has plenty: the tower encodes there and stays, since the reserve is free beside it.</summary>
    [Fact]
    public void StageZeroShort_EncodesOnTheRoomierDevice_AndKeepsTheTower()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target0 = new CpuBackend(), target1 = new CpuBackend();
        IBackend stage0 = Device(target0, 0, need - 1, out _);
        IBackend stage1 = Device(target1, 1, 20 * Gib, out DeviceStandIn guard1);
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null), new Qwen4ImageTower.Device(stage1, null)]);

        tower.Encode(Image(), 8, 8);

        Assert.Same(stage1, tower.ResidentOn);
        Assert.Empty(guard1.FreedWeights);

        TextDeviceSlot warm = new()
        {
            LoadedPath = "warm.gguf", Qwen4Tower = tower,
            PlannedPlacement = new(TextPlacementMode.Gpu, true, ["cuda:1"], 0, Gib, 20 * Gib, "resident"),
        };
        MemoryPolicy cap = new() { VramLimit = "4GiB" };
        TextRequest text = new() { Messages = [new() { Role = TextRole.User, Content = "text" }], Memory = cap };
        string? Validate(TextRequest request) => GgufRouteAdmission.Validate("warm.gguf", "qwen4exp", "cuda:1", [], 1, request, warm);
        Assert.Null(Validate(text));
        Assert.Same(stage1, tower.ResidentOn);
        Assert.Throws<NotSupportedException>(() => Validate(text with { Memory = cap with { RamLimit = "8GiB" } }));
        Assert.Throws<NotSupportedException>(() => Validate(text with { Memory = cap with { PinnedRamLimit = "1GiB" } }));
        Assert.Throws<NotSupportedException>(() => Validate(text with
        {
            Messages = [new() { Role = TextRole.User, Content = "describe", Images = [new() { Width = 1, Height = 1, Rgb = [1, 2, 3] }] }],
        }));

        // A later VRAM-capped text request can return the owned tower immediately, even with no
        // reservation from expert storage. A second release does not touch any other weights.
        tower.ReleaseForCappedText();
        Assert.Null(tower.ResidentOn);
        Assert.Null(Validate(text));
        Assert.Throws<NotSupportedException>(() => Validate(text with { Memory = cap with { RamLimit = "8GiB" } }));
        Assert.NotEmpty(guard1.FreedWeights);
        int released = guard1.FreedWeights.Count;
        tower.ReleaseForCappedText();
        Assert.Equal(released, guard1.FreedWeights.Count);
    }

    /// <summary>An upload that fails part way is released: the tower is not left resident, every tensor that went up is among the weights freed, and
    /// the next image encodes on the same device.</summary>
    [Fact]
    public void UploadFailsPartWay_IsReleased_AndTheNextImageEncodes()
    {
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, 20 * Gib, out DeviceStandIn guard);
        guard.FailUploadAfter = 3;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null)]);

        Exception? failure = Record.Exception(() => tower.Encode(Image(), 8, 8));

        Assert.NotNull(failure);
        Assert.Null(tower.ResidentOn);
        Assert.Equal(3, guard.Uploaded.Count);
        Assert.All(guard.Uploaded, weight => Assert.Contains(weight, guard.FreedWeights));

        guard.FailUploadAfter = null;
        tower.Encode(Image(), 8, 8);

        Assert.True(tower.Loaded);
    }

    /// <summary>On a streaming backend the upload is queued and awaited through the streaming cache, not the persistent path, and unloading the tower
    /// evicts those tensors through <c>EvictAsync</c> and drains the pool.</summary>
    [Fact]
    public void StreamedUpload_IsAwaitedThenEvictedOnUnload_ThroughTheStreamingCache()
    {
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, 20 * Gib, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null)]);

        tower.Encode(Image(), 8, 8);

        Assert.Same(stage0, tower.ResidentOn);
        Assert.NotEmpty(guard.Streaming!.Uploaded);
        Assert.Equal(1, guard.Streaming.Awaited);
        Assert.Empty(guard.Uploaded);

        tower.Dispose();

        Assert.All(guard.Streaming.Uploaded, weight => Assert.Contains(weight, guard.Streaming.Evicted));
        Assert.Equal(1, guard.Streaming.Drained);
        Assert.Empty(guard.FreedWeights);
    }

    /// <summary>A streamed upload that fails part way is evicted, the tower is not left resident, and the next image encodes.</summary>
    [Fact]
    public void StreamedUpload_FailsPartWay_IsEvicted_AndTheNextImageEncodes()
    {
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, 20 * Gib, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache { FailUploadAfter = 3 };
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null)]);

        Exception? failure = Record.Exception(() => tower.Encode(Image(), 8, 8));

        Assert.NotNull(failure);
        Assert.Null(tower.ResidentOn);
        Assert.Equal(3, guard.Streaming!.Uploaded.Count);
        Assert.All(guard.Streaming.Uploaded, weight => Assert.Contains(weight, guard.Streaming.Evicted));

        guard.Streaming.FailUploadAfter = null;
        tower.Encode(Image(), 8, 8);

        Assert.Same(stage0, tower.ResidentOn);
    }

    /// <summary>A streamed upload that runs out of memory is released, and the retry reserves the shortfall from the expert cache's budget (the
    /// weights plus the measured overhead, less the driver's free memory, at least the floor) and trims to it. The upload then runs once more
    /// and succeeds, and the tower stays resident on the reserved room.</summary>
    [Fact]
    public void StreamedUpload_OutOfMemory_RetriesOnceAfterTheShortfallReserve()
    {
        const long free = 100 * Mib;
        Assert.True(Qwen3VlEncoder.EstimateDeviceBytes(_mmproj) < free, "the first attempt must not reserve, so the retry is the only reserve");
        (int count, long weights) = WeightFootprint();
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, free, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache { OutOfMemoryAttempts = 1 };
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes, resident = experts.Cache.ResidentBytes;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);

        tower.Encode(Image(), 8, 8);

        long expectedReserve = Math.Max(Qwen4ImageTower.MinRetryTrimBytes, weights + Qwen4ImageTower.UploadOverheadBytes - free);
        Assert.Equal(budget - expectedReserve, experts.Cache.BudgetBytes);
        Assert.True(experts.Cache.ResidentBytes <= experts.Cache.BudgetBytes, "the cache gave back down to the lowered budget");
        Assert.True(resident - experts.Cache.ResidentBytes >= expectedReserve, "the cache gave back the reserve");
        Assert.Equal(1, guard.Streaming!.Awaited);
        // The failed attempt's three tensors, then every tensor of the retry.
        Assert.Equal(3 + count, guard.Streaming.Uploaded.Count);
        Assert.NotEmpty(guard.Streaming.Evicted);
        Assert.Same(stage0, tower.ResidentOn);
    }

    /// <summary>When the retry runs out of memory too, the image is refused by name with the driver's free memory and the cached experts, and the
    /// tower is released with the budget it reserved returned.</summary>
    [Fact]
    public void StreamedUpload_OutOfMemoryTwice_IsRefusedByName()
    {
        const long free = 100 * Mib;
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, free, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache { OutOfMemoryAttempts = 2 };
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => tower.Encode(Image(), 8, 8));

        Assert.Contains("cuda:0 100 MB free and", ex.Message);
        Assert.Contains("MB of cached experts", ex.Message);
        Assert.Contains("ran out of memory too", ex.Message);
        Assert.Null(tower.ResidentOn);
        Assert.NotEmpty(guard.Streaming!.Evicted);
        Assert.Equal(budget, experts.Cache.BudgetBytes);
    }

    /// <summary>On a streaming device without room, the tower reserves its room once: the expert cache's budget comes down by what the tower needs,
    /// its weights are uploaded, and the tower stays resident.</summary>
    [Fact]
    public void StreamedPressure_LowersTheBudgetOnce_AndTheTowerStaysResident()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        const long free = Mib / 2;
        Assert.True(need > free, "the device must lack room for the tower");
        (int count, _) = WeightFootprint();
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, free, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);

        tower.Encode(Image(), 8, 8);

        Assert.Equal(budget - need, experts.Cache.BudgetBytes);
        Assert.True(experts.Cache.ResidentBytes <= experts.Cache.BudgetBytes);
        Assert.Equal(count, guard.Streaming.Uploaded.Count);
        Assert.Equal(1, guard.Streaming.Awaited);
        Assert.Empty(guard.Streaming.Evicted);
        Assert.Same(stage0, tower.ResidentOn);
    }

    /// <summary>The next image on the same device does no upload and no trim, since the tower is resident. The cache then refills past its budget
    /// only as far as the lowered budget allows, so it never grows back into the tower's room.</summary>
    [Fact]
    public void SecondImage_NeedsNoUploadOrTrim_AndTheRefillStaysWithinTheLoweredBudget()
    {
        const long free = Mib / 2;
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, free, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);
        tower.Encode(Image(), 8, 8);
        long budget = experts.Cache.BudgetBytes;
        int uploaded = guard.Streaming!.Uploaded.Count, awaited = guard.Streaming.Awaited;

        tower.Encode(Image(), 8, 8);

        Assert.Equal(budget, experts.Cache.BudgetBytes);
        Assert.Equal(uploaded, guard.Streaming.Uploaded.Count);
        Assert.Equal(awaited, guard.Streaming.Awaited);
        Assert.Empty(guard.Streaming.Evicted);
        Assert.Same(stage0, tower.ResidentOn);

        long evictionsBefore = experts.Cache.Stats.Evictions;
        experts.Offload.Seed([(8, 64), (9, 64)], 64);

        // The refill seeds more than the room left under the lowered budget, so it must evict to stay within it.
        Assert.True(experts.Cache.Stats.Evictions > evictionsBefore, "the refill ran past the lowered budget, so it evicted to stay within it");
        Assert.Equal(budget, experts.Cache.BudgetBytes);
        Assert.True(experts.Cache.ResidentBytes <= budget, "the refill stayed within the lowered budget");
    }

    /// <summary>A device with room for the tower needs no reserve: the cache's budget is left alone, and the tower stays while the reserve is free
    /// beside it, so the next image needs no upload.</summary>
    [Fact]
    public void NoPressure_LeavesTheCacheBudgetAlone()
    {
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, 20 * Gib, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);

        tower.Encode(Image(), 8, 8);
        tower.Encode(Image(), 8, 8);

        Assert.Equal(budget, experts.Cache.BudgetBytes);
        Assert.Equal(1, guard.Streaming!.Awaited);
        Assert.Same(stage0, tower.ResidentOn);
    }

    /// <summary>Unloading the tower returns the budget it reserved, so the cache may grow back to its planned size, and the tower's tensors are
    /// evicted.</summary>
    [Fact]
    public void Unload_ReturnsTheReservedBudget()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, Mib / 2, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);
        tower.Encode(Image(), 8, 8);
        Assert.Equal(budget - need, experts.Cache.BudgetBytes);

        tower.Dispose();

        Assert.Equal(budget, experts.Cache.BudgetBytes);
        Assert.All(guard.Streaming!.Uploaded, weight => Assert.Contains(weight, guard.Streaming.Evicted));
    }

    /// <summary>A cache that holds less than its budget still gives the shortfall back: the budget comes down by what the tower needs, and the trim
    /// goes to the lower of the new budget and the resident bytes less the shortfall, so the room is real, not only on paper.</summary>
    [Fact]
    public void StreamedPressure_WithHeadroom_TrimsTheCacheByTheShortfall()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        long free = need / 2, shortfall = need - free;
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, free, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        experts.Cache.SetBudget(experts.Cache.ResidentBytes + need);
        long resident = experts.Cache.ResidentBytes;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);

        tower.Encode(Image(), 8, 8);

        // The budget ends where the trim leaves the cache, so refills cannot take the room the tower needs back.
        Assert.Equal(resident - shortfall, experts.Cache.BudgetBytes);
        Assert.True(experts.Cache.ResidentBytes <= resident - shortfall,
            $"the trim gave back the {shortfall >> 20} MB shortfall, not only the bytes above the lowered budget");
        Assert.Same(stage0, tower.ResidentOn);
    }

    /// <summary>At the expert cache's floor nothing can be reserved, so nothing is trimmed for the tower: the image is refused by name, and the
    /// tower's weights are not uploaded.</summary>
    [Fact]
    public void StreamedPressure_AtTheBudgetFloor_IsRefusedWithoutATrim()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, need / 2, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        experts.Cache.Trim(TextPlacementPlanner.MinExpertBudgetBytes);
        experts.Cache.SetBudget(TextPlacementPlanner.MinExpertBudgetBytes);
        long resident = experts.Cache.ResidentBytes;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)]);

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => tower.Encode(Image(), 8, 8));

        Assert.Contains("floor", ex.Message);
        Assert.Equal(TextPlacementPlanner.MinExpertBudgetBytes, experts.Cache.BudgetBytes);
        Assert.Equal(resident, experts.Cache.ResidentBytes);
        Assert.Empty(guard.Streaming!.Uploaded);
        Assert.Null(tower.ResidentOn);
    }

    /// <summary>The holes a streamed upload can take are the pool's reserved bytes it is not using; a backend that does not report the pool has
    /// none.</summary>
    [Fact]
    public void PoolHoles_AreTheReservedBytesThePoolIsNotUsing()
    {
        Assert.Equal(0, Qwen4ImageTower.PoolHoles(new DeviceMemoryUsage(Mib, 24 * Gib, -1, -1, -1, -1)));
        Assert.Equal(60, Qwen4ImageTower.PoolHoles(new DeviceMemoryUsage(Mib, 24 * Gib, 100, 40, -1, -1)));
        Assert.Equal(0, Qwen4ImageTower.PoolHoles(new DeviceMemoryUsage(Mib, 24 * Gib, 40, 100, -1, -1)));
    }

    /// <summary>The device fits the encode but not the reserve beside the tower: the tower is freed right after the encode.</summary>
    [Fact]
    public void NoReserveBesideTheTower_FreesItAfterTheEncode()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, need + Mib, out DeviceStandIn guard);
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null)]);

        tower.Encode(Image(), 8, 8);

        Assert.Null(tower.ResidentOn);
        Assert.NotEmpty(guard.FreedWeights);
    }

    /// <summary>No device has room and none caches experts: the image is refused by name with the MB needed and free, never run on the CPU.</summary>
    [Fact]
    public void NoRoomAnywhere_IsRefusedWithTheBytesNeededAndFree()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, Mib / 2, out _);
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null)]);

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => tower.Encode(Image(), 8, 8));

        Assert.Contains($"needs {need >> 20} MB", ex.Message);
        Assert.Contains("cuda:0 0 MB free", ex.Message);
        Assert.Contains("rather than encoded on the CPU", ex.Message);
        Assert.Null(tower.ResidentOn);
    }

    /// <summary>Bytes the memory pool holds reserved but unused do not count as free until it is trimmed: the placement trims each device before it
    /// reads, so a device whose pool holds the room is not refused.</summary>
    [Fact]
    public void Place_TrimsThePoolBeforeReadingFreeMemory()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = DeviceStandIn.Create(target, DeviceKind.Cuda(0), new DeviceMemoryUsage(Mib, 24 * Gib, -1, -1, -1, -1), out DeviceStandIn guard);
        guard.FreeAfterTrim = 20 * Gib;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, null)]);

        tower.Encode(Image(), 8, 8);

        Assert.True(guard.Trims >= 1);
    }

    /// <summary>The reservation recomputes the expert offload's host-copy cap once the budget is lowered, and the release recomputes it once the
    /// budget is back, so the cap always follows the budget the cache holds.</summary>
    [Fact]
    public void HostCopyCap_IsRecomputed_WhenTheReservationLowersTheBudget_AndWhenItIsReleased()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, Mib / 2, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        DateTime now = Start;
        List<long> budgetsAtRefresh = [];
        using Qwen4ImageTower tower = new(_mmproj,
            [new Qwen4ImageTower.Device(stage0, experts.Offload, () => budgetsAtRefresh.Add(experts.Cache.BudgetBytes))], () => now);

        tower.Encode(Image(), 8, 8);
        Assert.Equal(new[] { budget - need }, budgetsAtRefresh);

        now = now.Add(Qwen4ImageTower.IdleReleaseAfter);
        Assert.True(tower.ReleaseIfIdle());
        Assert.Equal(new[] { budget - need, budget }, budgetsAtRefresh);
    }

    /// <summary>A text request after the quiet period frees the reserved tower: its tensors are evicted, the budget and the cap return, and the cache
    /// may refill. Before the quiet period ends, the reservation stays.</summary>
    [Fact]
    public void IdleRelease_AfterTheQuietPeriod_FreesTheTower_AndRestoresTheBudget()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, Mib / 2, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        DateTime now = Start;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)], () => now);
        tower.Encode(Image(), 8, 8);

        now = now.Add(Qwen4ImageTower.IdleReleaseAfter - TimeSpan.FromSeconds(1));
        Assert.False(tower.ReleaseIfIdle());
        Assert.Equal(budget - need, experts.Cache.BudgetBytes);
        Assert.Same(stage0, tower.ResidentOn);

        now = now.AddSeconds(1);
        Assert.True(tower.ReleaseIfIdle());
        Assert.Equal(budget, experts.Cache.BudgetBytes);
        Assert.Null(tower.ResidentOn);
        Assert.All(guard.Streaming!.Uploaded, weight => Assert.Contains(weight, guard.Streaming.Evicted));
        Assert.Equal(2, guard.Streaming.Drained);
    }

    /// <summary>Images that keep arriving inside the quiet period keep the reservation: the release counts from the last image,
    /// not the first one.</summary>
    [Fact]
    public void IdleRelease_DoesNotRelease_WhileImagesKeepComing()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        (int count, _) = WeightFootprint();
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, Mib / 2, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        DateTime now = Start;
        using Qwen4ImageTower tower = new(_mmproj, [new Qwen4ImageTower.Device(stage0, experts.Offload)], () => now);

        tower.Encode(Image(), 8, 8);
        for (int i = 0; i < 2; i++)
        {
            now = now.Add(TimeSpan.FromSeconds(50));
            tower.Encode(Image(), 8, 8);
        }
        now = now.Add(TimeSpan.FromSeconds(50));

        Assert.False(tower.ReleaseIfIdle());
        Assert.Equal(budget - need, experts.Cache.BudgetBytes);
        Assert.Same(stage0, tower.ResidentOn);
        Assert.Equal(count, guard.Streaming.Uploaded.Count);
    }

    /// <summary>A tower that fits beside its cache holds no reservation, so the quiet period does not release it: it is freed after its encode, as
    /// before, or kept only while the reserve stays free.</summary>
    [Fact]
    public void IdleRelease_LeavesAKeptTowerWithNoReservationAlone()
    {
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, 20 * Gib, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        DateTime now = Start;
        List<long> budgetsAtRefresh = [];
        using Qwen4ImageTower tower = new(_mmproj,
            [new Qwen4ImageTower.Device(stage0, experts.Offload, () => budgetsAtRefresh.Add(experts.Cache.BudgetBytes))], () => now);
        tower.Encode(Image(), 8, 8);

        now = now.Add(TimeSpan.FromMinutes(5));

        Assert.False(tower.ReleaseIfIdle());
        Assert.Same(stage0, tower.ResidentOn);
        Assert.Empty(budgetsAtRefresh);
    }

    /// <summary>After an idle release, the next image reserves again: the budget comes down once more, the cap follows it, the weights are uploaded
    /// once more, and the image encodes.</summary>
    [Fact]
    public void ReReserve_AfterAnIdleRelease_ReservesAgain_AndEncodes()
    {
        long need = Qwen3VlEncoder.EstimateDeviceBytes(_mmproj);
        (int count, _) = WeightFootprint();
        using IBackend target = new CpuBackend();
        IBackend stage0 = Device(target, 0, Mib / 2, out DeviceStandIn guard);
        guard.Streaming = new FakeStreamingCache();
        using SeededExperts experts = new();
        long budget = experts.Cache.BudgetBytes;
        DateTime now = Start;
        List<long> budgetsAtRefresh = [];
        using Qwen4ImageTower tower = new(_mmproj,
            [new Qwen4ImageTower.Device(stage0, experts.Offload, () => budgetsAtRefresh.Add(experts.Cache.BudgetBytes))], () => now);
        tower.Encode(Image(), 8, 8);
        now = now.Add(Qwen4ImageTower.IdleReleaseAfter);
        Assert.True(tower.ReleaseIfIdle());
        long residentAfterRelease = experts.Cache.ResidentBytes;

        tower.Encode(Image(), 8, 8);

        // The fake cache does not refill after the release, and its driver free bytes do not change, so the second reserve's shortfall is the same
        // as the first's: the tower's need less the free memory the device has. The budget ends at the residency less that shortfall,
        // as the first's did.
        long shortfall = need - Mib / 2;
        long afterSecond = Math.Min(budget - need, residentAfterRelease - shortfall);
        Assert.Equal(afterSecond, experts.Cache.BudgetBytes);
        Assert.Equal(new[] { budget - need, budget, afterSecond }, budgetsAtRefresh);
        Assert.Equal(2 * count, guard.Streaming.Uploaded.Count);
        Assert.Equal(2, guard.Streaming.Awaited);
        Assert.Same(stage0, tower.ResidentOn);
    }

    private static readonly DateTime Start = new(2026, 12, 13, 12, 0, 0, DateTimeKind.Utc);

    private static IBackend Device(IBackend target, int ordinal, long free, out DeviceStandIn guard) =>
        DeviceStandIn.Create(target, DeviceKind.Cuda(ordinal), new DeviceMemoryUsage(free, 24 * Gib, -1, -1, -1, -1), out guard);

    private static byte[] Image()
    {
        byte[] rgb = new byte[8 * 8 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i * 37);
        return rgb;
    }

    /// <summary>A streaming weight cache that records what a streamed upload queued, awaited, evicted and drained, and fails an upload once
    /// asked.</summary>
    public sealed class FakeStreamingCache : IStreamingWeightCache
    {
        public List<Tensor> Uploaded { get; } = [];
        public List<Tensor> Evicted { get; } = [];
        public int Awaited { get; private set; }
        public int Drained { get; private set; }
        /// <summary>Throws after this many tensors when set. The real cache unregisters what it uploaded before it rethrows; this stand-in
        /// keeps those tensors, so the tower's Release evicts them instead. Either way nothing stays resident.</summary>
        public int? FailUploadAfter { get; set; }

        /// <summary>How many of the next uploads run out of memory: each takes three tensors, then throws <see cref="OutOfVramException"/>, the way a
        /// full device refuses the next allocation.</summary>
        public int OutOfMemoryAttempts { get; set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            bool outOfMemory = OutOfMemoryAttempts > 0;
            if (outOfMemory) OutOfMemoryAttempts--;
            int attemptTensors = 0;
            foreach (Tensor weight in weights)
            {
                if (FailUploadAfter is { } after && Uploaded.Count >= after)
                    throw new InvalidOperationException($"stand-in: the streamed upload stopped after {after} tensors");
                if (outOfMemory && attemptTensors++ == 3) throw new OutOfVramException(5 * Mib, 4 * Mib, 24 * Gib);
                Uploaded.Add(weight);
            }
            return new StreamingUploadToken((nint)1, this);
        }

        public void AwaitWeights(StreamingUploadToken token) => Awaited++;

        public void EvictAsync(IEnumerable<Tensor> weights) => Evicted.AddRange(weights);

        public long QueryAvailableWeightCacheBytes(long activationReserve) => 0;

        public void DrainAndReleasePool() => Drained++;
    }

    /// <summary>The tower's device tensors and their bytes, from the mmproj the tests write.</summary>
    private (int Count, long Bytes) WeightFootprint()
    {
        using Qwen3VlEncoder encoder = Qwen3VlEncoder.Load(_mmproj);
        return Qwen4ImageTower.WeightFootprint(encoder.DeviceWeights);
    }

    /// <summary>An expert offload whose cache holds 512 shape-only experts (eight layers of 64, about 0.9 GB) and is full at its budget, the state a
    /// long-running cache is in, so a reserve has resident bytes to give back. Two more layers are registered for the tests that refill past the
    /// budget. The fake cache never reads the bytes, so the tensors are never allocated.</summary>
    private sealed class SeededExperts : IDisposable
    {
        private readonly List<Tensor> _tensors = [];
        private readonly Dictionary<ExpertKey, ExpertWeights> _weights = [];

        public SeededExperts()
        {
            Cache = new FakeExpertCache(1L << 30);
            Offload = new MoeExpertOffload(Cache, new NullHostRunner(), new DecayedLfuHysteresisPolicy(0.99, 0.25));
            for (int layer = 0; layer < 10; layer++) Offload.RegisterLayer(layer, 64, Resolve);
            Offload.Seed([(0, 64), (1, 64), (2, 64), (3, 64), (4, 64), (5, 64), (6, 64), (7, 64)], 64);
            Cache.SetBudget(Cache.ResidentBytes);
        }

        public FakeExpertCache Cache { get; }

        public MoeExpertOffload Offload { get; }

        private ExpertWeights Resolve(ExpertKey key)
        {
            if (_weights.TryGetValue(key, out ExpertWeights? known)) return known;
            Tensor gate = new(new TensorShape(512, 2048), DType.Q4_K), up = new(new TensorShape(512, 2048), DType.Q4_K);
            Tensor down = new(new TensorShape(2048, 512), DType.Q5_K);
            _tensors.AddRange([gate, up, down]);
            return _weights[key] = new ExpertWeights(key, new ExpertMatrix(gate), new ExpertMatrix(down), new ExpertMatrix(up));
        }

        public void Dispose()
        {
            Offload.Dispose();
            foreach (Tensor tensor in _tensors) tensor.Dispose();
        }
    }

    /// <summary>An expert cache whose uploads complete at once and whose fences complete three releases after they are recorded: a stand-in for the
    /// GPU's expert cache that holds resident bytes a trim can give back.</summary>
    private sealed class FakeExpertCache(long budgetBytes) : ExpertCacheBase(budgetBytes)
    {
        private long _fences;

        protected override object? BeginUpload(ExpertWeights weights) => null;

        protected override void AwaitUpload(object pending) { }

        protected override void Evict(ExpertWeights weights) { }

        protected override object RecordFence() => ++_fences;

        protected override bool IsFenceDone(object fence) => (long)fence <= _fences - 3;

        protected override void WaitFence(object fence) { }

        protected override void DestroyFence(object fence) { }

        protected override void Drain() { }
    }

    /// <summary>The host runner the seeded experts never call: no expert runs on the host in these tests.</summary>
    private sealed class NullHostRunner : IExpertHostRunner
    {
        public void Run(ExpertProgram program, ExpertKey key, ReadOnlySpan<float> x, int rows, Span<float> y) => y.Clear();
    }

    /// <summary>A CPU backend that names a CUDA device, reports a fixed memory reading and records the weights freed on it.</summary>
    public class DeviceStandIn : DispatchProxy
    {
        private DeviceKind _device;
        private DeviceMemoryUsage _memory;

        public List<Tensor> FreedWeights { get; } = [];

        /// <summary>The weights a successful or partly failed upload took, in order.</summary>
        public List<Tensor> Uploaded { get; } = [];

        /// <summary>When set, an upload throws once this many tensors have gone up, the way a full device refuses the next allocation.</summary>
        public int? FailUploadAfter { get; set; }

        /// <summary>How many times the pool was trimmed.</summary>
        public int Trims { get; private set; }

        /// <summary>The free bytes the device reports once its pool is trimmed; null leaves the reading as it was.</summary>
        public long? FreeAfterTrim { get; set; }

        /// <summary>The streaming cache the device reports; null for a backend without one, which is the persistent path.</summary>
        public FakeStreamingCache? Streaming { get; set; }

        public static IBackend Create(IBackend target, DeviceKind device, DeviceMemoryUsage memory, out DeviceStandIn guard)
        {
            IBackend proxy = Create<IBackend, DeviceStandIn>();
            guard = (DeviceStandIn)(object)proxy;
            guard._device = device;
            guard._memory = memory;
            HashSet<string> intercepted = new(StringComparer.Ordinal)
            {
                "get_" + nameof(IBackend.Device), nameof(IBackend.GetDeviceMemoryUsage), nameof(IBackend.FreeWeights), nameof(IBackend.TrimMemoryPool),
                nameof(IBackend.PreloadWeights), "get_" + nameof(IBackend.StreamingCache),
            };
            return ForwardingBackend.Create(target, null, proxy, intercepted);
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string name = targetMethod?.Name ?? string.Empty;
            if (name == "get_" + nameof(IBackend.Device)) return _device;
            if (name == nameof(IBackend.GetDeviceMemoryUsage)) return _memory;
            if (name == "get_" + nameof(IBackend.StreamingCache)) return Streaming;
            if (name == nameof(IBackend.TrimMemoryPool))
            {
                Trims++;
                if (FreeAfterTrim is { } free) _memory = _memory with { FreeBytes = free };
                return null;
            }
            if (name == nameof(IBackend.FreeWeights) && args is { Length: > 0 } && args[0] is IEnumerable<Tensor> freed) FreedWeights.AddRange(freed);
            if (name == nameof(IBackend.PreloadWeights) && args is { Length: > 0 } && args[0] is IEnumerable<Tensor> upload)
            {
                foreach (Tensor weight in upload)
                {
                    if (FailUploadAfter is { } after && Uploaded.Count >= after)
                        throw new InvalidOperationException($"stand-in: the upload stopped after {after} tensors");
                    Uploaded.Add(weight);
                }
            }
            return null;
        }
    }
}
