using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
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

    /// <summary>The weights the driver must hold are the uploaded tensors at their device size: more than none, and less than the estimate, which
    /// adds the activations.</summary>
    [Fact]
    public void WeightBytes_CountsTheUploadedTensorsOnly()
    {
        using Qwen3VlEncoder encoder = Qwen3VlEncoder.Load(_mmproj);

        (int count, long weights) = Qwen4ImageTower.WeightFootprint(encoder.DeviceWeights);

        Assert.True(count > 0);
        Assert.True(weights > 0);
        Assert.True(weights < Qwen3VlEncoder.EstimateDeviceBytes(_mmproj));
    }

    /// <summary>A small shortfall after the first trim costs one minimum step, not a doubled one: a margin on the target does not evict
    /// the cache.</summary>
    [Fact]
    public void ReclaimDriverRoom_ASmallShortfall_CostsOneMinimumStep()
    {
        FakeCache cache = new(resident: 13 * Gib, driverFree: 1 * Gib + 200 * Mib, freesAt: long.MaxValue);

        Qwen4ImageTower.Reclaim reclaim = cache.Reclaim(need: 1 * Gib + 900 * Mib, firstTrim: 650 * Mib);

        Assert.Equal(2, reclaim.Trims);
        Assert.Equal(650 * Mib + Qwen4ImageTower.MinReclaimStepBytes, reclaim.GaveBytes);
        Assert.True(reclaim.FreeBytes >= 1 * Gib + 900 * Mib);
    }

    /// <summary>The first trim frees the driver what it evicted, so the loop stops after one trim.</summary>
    [Fact]
    public void ReclaimDriverRoom_StopsAtTheFirstTrimThatGivesRoom()
    {
        FakeCache cache = new(resident: 13 * Gib, driverFree: 1 * Gib, freesAt: long.MaxValue);

        Qwen4ImageTower.Reclaim reclaim = cache.Reclaim(need: 1 * Gib + 600 * Mib, firstTrim: 650 * Mib);

        Assert.Equal(1, reclaim.Trims);
        Assert.Equal(650 * Mib, reclaim.GaveBytes);
        Assert.Equal(1 * Gib + 650 * Mib, reclaim.FreeBytes);
        Assert.Equal(1, cache.TrimPoolCalls);
    }

    /// <summary>The driver frees nothing until the cache is down to a quarter (the evicted blocks share memory with resident experts). Each trim
    /// evicts the shortfall the driver still reports, so the loop stops at the trim that crosses the quarter, and the eviction overshoots that
    /// point by at most one shortfall.</summary>
    [Fact]
    public void ReclaimDriverRoom_EvictsPastTheShortfall_UntilTheDriverReportsRoom()
    {
        long start = 13 * Gib, freesAt = start / 4, baseFree = 1 * Gib + 200 * Mib, need = 2 * Gib + 500 * Mib;
        FakeCache cache = new(resident: start, driverFree: baseFree, freesAt: freesAt);

        Qwen4ImageTower.Reclaim reclaim = cache.Reclaim(need: need, firstTrim: 650 * Mib);

        Assert.True(reclaim.FreeBytes >= need);
        Assert.True(reclaim.Trims > 1);
        Assert.True(cache.Resident <= freesAt);
        Assert.Equal(start - cache.Resident, reclaim.GaveBytes);
        Assert.Equal(reclaim.Trims, cache.TrimPoolCalls);
        // The crossing trim is the last one; before it, each trim evicted the shortfall (need - baseFree) and the driver reported nothing.
        long crossing = start - freesAt, shortfall = need - baseFree;
        Assert.True(reclaim.GaveBytes <= 650 * Mib + crossing + shortfall, $"evicted {reclaim.GaveBytes >> 20} MB");
    }

    /// <summary>When no amount of eviction gives the driver room, the loop evicts the whole cache and reports the free bytes it has,
    /// for the caller to refuse.</summary>
    [Fact]
    public void ReclaimDriverRoom_EmptiesTheCacheWhenTheDriverNeverReportsRoom()
    {
        long start = 4 * Gib;
        FakeCache cache = new(resident: start, driverFree: 1 * Gib, freesAt: -1);

        Qwen4ImageTower.Reclaim reclaim = cache.Reclaim(need: 2 * Gib, firstTrim: 650 * Mib);

        Assert.True(reclaim.FreeBytes < 2 * Gib);
        Assert.Equal(0, cache.Resident);
        Assert.Equal(start, reclaim.GaveBytes);
    }

    /// <summary>Pinned experts cannot be evicted: when a trim evicts nothing the loop stops rather than repeating it.</summary>
    [Fact]
    public void ReclaimDriverRoom_StopsWhenNothingIsEvictable()
    {
        FakeCache cache = new(resident: 2 * Gib, driverFree: 1 * Gib, freesAt: -1, evictable: 0);

        Qwen4ImageTower.Reclaim reclaim = cache.Reclaim(need: 2 * Gib, firstTrim: 650 * Mib);

        Assert.Equal(1, reclaim.Trims);
        Assert.Equal(0, reclaim.GaveBytes);
        Assert.Equal(2 * Gib, cache.Resident);
    }

    /// <summary>Stands in for an expert cache and a device's driver: the driver reports the bytes evicted as free once the cache is at or below
    /// <c>freesAt</c> (<c>long.MaxValue</c>: always; <c>-1</c>: never), and <c>evictable</c> bounds what can be evicted
    /// (pinned experts stay).</summary>
    private sealed class FakeCache(long resident, long driverFree, long freesAt, long? evictable = null)
    {
        private readonly long _start = resident;
        private readonly long _evictable = evictable ?? resident;
        private readonly long _baseFree = driverFree;

        public long Resident { get; private set; } = resident;
        public int TrimPoolCalls { get; private set; }

        public Qwen4ImageTower.Reclaim Reclaim(long need, long firstTrim) =>
            Qwen4ImageTower.ReclaimDriverRoom(need, firstTrim, () => Resident, Trim, () => TrimPoolCalls++, Free);

        private long Trim(long target)
        {
            long floor = Math.Max(_start - _evictable, target);
            long before = Resident;
            if (floor < Resident) Resident = floor;
            return before - Resident;
        }

        private long Free() => _baseFree + (Resident <= freesAt ? _start - Resident : 0);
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
        public int? FailUploadAfter { get; set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights)
            {
                if (FailUploadAfter is { } after && Uploaded.Count >= after)
                    throw new InvalidOperationException($"stand-in: the streamed upload stopped after {after} tensors");
                Uploaded.Add(weight);
            }
            return new StreamingUploadToken((nint)1, this);
        }

        public void AwaitWeights(StreamingUploadToken token) => Awaited++;

        public void EvictAsync(IEnumerable<Tensor> weights) => Evicted.AddRange(weights);

        public long QueryAvailableWeightCacheBytes(long activationReserve) => 0;

        public void DrainAndReleasePool() => Drained++;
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
