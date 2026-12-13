using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;

namespace HartsyInference.Engine.Services;

/// <summary>
/// A qwen4exp model's Qwen3-VL mmproj tower, loaded on the first image instead of with the model, so a text-only load plans, places and
/// sizes its expert caches exactly as it would without the sidecar. Each image is encoded on the device with room at that moment (the
/// stage-0 card first, where the rows are spliced), and the tower stays there only while the device keeps the planner's reserve
/// (<see cref="TextPlacementPlanner.ReserveBytes"/>) free beside it. When no device has room, an expert cache on one of them evicts through
/// <see cref="Core.Backends.Experts.ExpertCacheBase.Trim"/> to make room. On a streaming backend (CUDA) the budget is the driver's free memory plus
/// the pool's holes, and one trim covers its shortfall; otherwise the trim repeats until the driver reports the tower's room (reading it after each
/// trim). The tower is freed right after the encode, so the cache refills within its unchanged budget. Not thread-safe: the caller holds the
/// slot lock.
/// </summary>
internal sealed class Qwen4ImageTower : IDisposable
{
    private readonly IReadOnlyList<Device> _devices;
    private Qwen3VlEncoder? _encoder;
    private Device? _resident;
    private long _needBytes = -1;
    private long _weightBytes = -1;
    private int _weightCount, _disposed;

    /// <summary>What the persistent upload takes beyond the weights' bytes: 159 MB on the A40 (440 tensors, 1,690 MB of weights; the driver's
    /// free memory went 3,658 → 1,808 MB, logged by <see cref="Place"/> after each upload). The streamed upload takes its bytes from the pool's
    /// holes first.</summary>
    internal const long UploadHeadroomBytes = 160L << 20;

    /// <summary>The smallest step a reclaim trim evicts: a trim frees the driver nothing for a while, so steps stay this size at least.</summary>
    internal const long MinReclaimStepBytes = 128L << 20;

    /// <param name="mmprojPath">The Qwen3-VL sidecar.</param>
    /// <param name="devices">Where the tower may run, the stage-0 backend first, each once, with the expert offload on it when there is one.</param>
    internal Qwen4ImageTower(string mmprojPath, IReadOnlyList<Device> devices)
    {
        ArgumentException.ThrowIfNullOrEmpty(mmprojPath);
        ArgumentNullException.ThrowIfNull(devices);
        if (devices.Count == 0) throw new ArgumentException("The tower needs at least one device.", nameof(devices));
        MmprojPath = mmprojPath;
        _devices = devices;
    }

    /// <summary>The sidecar the tower loads from.</summary>
    internal string MmprojPath { get; }

    /// <summary>True once the host copy of the tower is loaded (the first image).</summary>
    internal bool Loaded => _encoder is not null;

    /// <summary>The backend whose memory holds the tower between images, or null.</summary>
    internal IBackend? ResidentOn => _resident?.Backend;

    /// <summary>Encodes one RGB image into the merged rows the trunk splices in. Loads the tower on the first call. The rows come back on the
    /// host because the trunk builds its prefill stream there (the embedding rows are decoded on the host), so no further copy is made.</summary>
    /// <exception cref="NotSupportedException">No device has room for the tower, even after an expert cache gives back what it holds.</exception>
    internal Qwen4ImageFeatures Encode(byte[] rgb, int width, int height)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(rgb);
        if (_encoder is null)
        {
            Logs.Info($"[Qwen4ImageTower] Loading '{Path.GetFileName(MmprojPath)}' for the first image.");
            _encoder = Qwen3VlEncoder.Load(MmprojPath);
        }
        if (_needBytes < 0) _needBytes = Qwen3VlEncoder.EstimateDeviceBytes(MmprojPath, Qwen3VlEncoder.DefaultMaxPixels);
        if (_weightBytes < 0) (_weightCount, _weightBytes) = WeightFootprint(_encoder.DeviceWeights);
        using Tensor px = _encoder.PreprocessImage(rgb, width, height, Qwen3VlEncoder.DefaultMaxPixels);
        (Device device, bool trimmed) = _resident is { } kept ? (kept, false) : Place();
        Qwen4ImageFeatures features;
        try
        {
            features = Qwen4VisionInput.Encode(device.Backend, _encoder, px, _encoder.PatchSize, _encoder.Merge);
        }
        catch
        {
            Release(device, "the encode failed");
            throw;
        }
        AfterEncode(device, trimmed);
        return features;
    }

    /// <summary>Which device encodes: stage 0 when its free memory holds <paramref name="needBytes"/>, else the device with the most free memory
    /// that does; failing both, the device whose expert cache can give back the shortfall (stage 0 first, else the smallest trim). Device -1
    /// when none can.</summary>
    /// <param name="freeBytes">Free memory per device, stage 0 first.</param>
    /// <param name="cachedBytes">Expert bytes each device's cache holds now (0 without a cache).</param>
    internal static Choice Choose(IReadOnlyList<long> freeBytes, IReadOnlyList<long> cachedBytes, long needBytes)
    {
        if (freeBytes[0] >= needBytes) return new Choice(0, 0);
        int best = -1;
        for (int i = 1; i < freeBytes.Count; i++)
            if (freeBytes[i] >= needBytes && (best < 0 || freeBytes[i] > freeBytes[best])) best = i;
        if (best >= 0) return new Choice(best, 0);
        for (int i = 0; i < freeBytes.Count; i++)
        {
            if (freeBytes[i] + cachedBytes[i] < needBytes) continue;
            if (i == 0) return new Choice(0, needBytes - freeBytes[0]);
            if (best < 0 || freeBytes[i] > freeBytes[best]) best = i;
        }
        return best >= 0 ? new Choice(best, needBytes - freeBytes[best]) : new Choice(-1, 0);
    }

    /// <summary>True when the tower may stay on a device that has <paramref name="freeBytes"/> free with it loaded: the planner's reserve is still
    /// free after the room the device's expert cache may still grow into (<paramref name="cacheGrowthBytes"/>).</summary>
    internal static bool Keeps(long freeBytes, long cacheGrowthBytes) => freeBytes - cacheGrowthBytes >= TextPlacementPlanner.ReserveBytes;

    /// <summary>The pool's reserved bytes it is not using: room a streamed upload or the activations take without the driver. Zero when the backend
    /// does not report the pool.</summary>
    internal static long PoolHoles(DeviceMemoryUsage usage) =>
        usage.PoolReservedBytes < 0 || usage.PoolUsedBytes < 0 ? 0 : Math.Max(0, usage.PoolReservedBytes - usage.PoolUsedBytes);

    /// <summary>The tower's device weights: the tensors <see cref="Qwen3VlEncoder.DeviceWeights"/> uploads, and their bytes at device size. These
    /// are persistent (synchronous) allocations on a backend without a streaming cache, which the driver itself must report free; on CUDA they come
    /// from the stream-ordered pool, beside the holes an expert trim leaves.</summary>
    internal static (int Count, long Bytes) WeightFootprint(IEnumerable<Tensor> weights)
    {
        int count = 0;
        long total = 0;
        foreach (Tensor weight in weights)
        {
            count++;
            total += weight.DType.ComputeByteCount(weight.ElementCount);
        }
        return (count, total);
    }

    /// <summary>
    /// Evicts from an expert cache until the driver reports <paramref name="needBytes"/> free. Used only by a backend without a streaming cache: the
    /// only backend that has one (CUDA) takes the streamed path, so this loop has no caller on a shipped route today.
    /// Evicts from an expert cache until the driver reports <paramref name="needBytes"/> free. The first trim targets the shortfall
    /// (<paramref name="firstTrimBytes"/>); each later one evicts the shortfall the driver still reports, at least <see cref="MinReclaimStepBytes"/>.
    /// The driver is read after every trim, so the loop stops as soon as the room is there. The blocks a trim evicts reach the driver only once a
    /// whole pool block is free, so a trim can free nothing for a while; a step that covers the shortfall overshoots the room by at most one
    /// shortfall, where a doubled step overshot by as much as the eviction so far. Each trim is logged with the driver's reading.
    /// The loop also stops when the cache has nothing left it can evict (pinned experts stay); the caller then decides whether the room is enough.
    /// <paramref name="trimTo"/> evicts until the cache holds at most the target and returns the bytes evicted.
    /// </summary>
    internal static Reclaim ReclaimDriverRoom(long needBytes, long firstTrimBytes, Func<long> residentBytes, Func<long, long> trimTo,
        Action trimPool, Func<long> freeBytes)
    {
        long gave = 0, step = Math.Max(1, firstTrimBytes), free;
        int trims = 0;
        while (true)
        {
            long freeBefore = Math.Max(0, freeBytes());
            long evicted = trimTo(Math.Max(0, residentBytes() - step));
            gave += evicted;
            trims++;
            trimPool();
            free = Math.Max(0, freeBytes());
            Logs.Info($"[Qwen4ImageTower] Reclaim trim {trims}: evicted {evicted >> 20} MB ({gave >> 20} MB in all); the driver's free memory "
                + $"{freeBefore >> 20} → {free >> 20} MB, needs {needBytes >> 20} MB.");
            if (free >= needBytes || evicted == 0 || residentBytes() == 0) return new Reclaim(gave, free, trims);
            step = Math.Max(MinReclaimStepBytes, needBytes - free);
        }
    }

    /// <summary>The refusal when no device has room: the bytes the tower needs and what each device has free and cached.</summary>
    internal static string NoRoomMessage(long needBytes, IReadOnlyList<string> names, IReadOnlyList<long> freeBytes, IReadOnlyList<long> cachedBytes)
    {
        string[] parts = new string[names.Count];
        for (int i = 0; i < names.Count; i++)
            parts[i] = $"{names[i]} {freeBytes[i] >> 20} MB free" + (cachedBytes[i] > 0 ? $" and {cachedBytes[i] >> 20} MB of cached experts" : "");
        return $"The Qwen4 image tower needs {needBytes >> 20} MB on one device; none has it ({string.Join(", ", parts)}). "
            + "The image is refused rather than encoded on the CPU; text requests are unaffected.";
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (_resident is { } kept) Release(kept, "the model unloads");
        _encoder?.Dispose();
        _encoder = null;
    }

    /// <summary>Picks the device by its free memory now and uploads the tower there, trimming an expert cache first when that is the only room.</summary>
    private (Device Device, bool Trimmed) Place()
    {
        if (_devices[0].Backend.Device.IsCpu) return (_devices[0], false);
        long[] free = new long[_devices.Count], cached = new long[_devices.Count];
        string[] names = new string[_devices.Count];
        for (int i = 0; i < _devices.Count; i++)
        {
            _devices[i].Backend.TrimMemoryPool();   // bytes the pool holds reserved but unused are not free to the driver
            free[i] = Math.Max(0, _devices[i].Backend.GetDeviceMemoryUsage().FreeBytes);
            cached[i] = _devices[i].Offload?.CacheBase.ResidentBytes ?? 0;
            names[i] = _devices[i].Backend.Device.ToString();
        }
        Choice choice = Choose(free, cached, _needBytes);
        if (choice.Device < 0) throw new NotSupportedException(NoRoomMessage(_needBytes, names, free, cached));
        Device device = _devices[choice.Device];
        // A backend with a streaming cache (CUDA) uploads the tower from its stream-ordered pool, so its tensors fill the holes an expert trim
        // leaves as well as driver memory. The budget is then the driver's free memory plus the pool's holes, and the trim covers the shortfall
        // of that total; a driver-only target would make the trim wait on whole pool blocks emptying.
        IStreamingWeightCache? streaming = device.Backend.StreamingCache;
        if (choice.TrimBytes > 0)
        {
            Core.Backends.Experts.ExpertCacheBase cache = device.Offload!.CacheBase;
            DeviceMemoryUsage before = device.Backend.GetDeviceMemoryUsage();
            long freeBefore = free[choice.Device];
            // The upload's persistent allocations need the driver to report the weights and their overhead free. The activations come from the
            // stream-ordered pool: an evicted expert gives them a hole in the pool before the driver sees any of it. The cuBLASLt workspace is not
            // in the target: when the driver has none, cuBLASLt falls back to zero-workspace plans, as it does on main.
            long target = _weightBytes + UploadHeadroomBytes;
            Reclaim reclaim;
            if (streaming is not null || freeBefore >= target)
            {
                // A streaming upload takes the pool's holes as well as the driver's memory, so the trim gives the pool the holes the upload and the
                // activations lack. Otherwise the driver already has the upload's room, and the trim only gives the activations' holes.
                long holes = PoolHoles(before);
                long holesShort = Math.Max(0, choice.TrimBytes - holes);
                long gave = holesShort > 0 ? cache.Trim(Math.Max(0, cache.ResidentBytes - holesShort)) : 0;
                reclaim = new Reclaim(gave, freeBefore, holesShort > 0 ? 1 : 0);
            }
            else
            {
                // The driver is short of the upload's room: evict until it reports the room (the first trim is the shortfall the placement chose).
                reclaim = ReclaimDriverRoom(target, choice.TrimBytes, () => cache.ResidentBytes, cache.Trim,
                    device.Backend.TrimMemoryPool, () => device.Backend.GetDeviceMemoryUsage().FreeBytes);
            }
            // The evicted experts' frees are queued on the compute stream, and the pool counts them as used until they run. Sync before the
            // reading, so the log, the refusal and the upload all see the holes the trim made.
            if (streaming is not null) device.Backend.Sync();
            DeviceMemoryUsage after = device.Backend.GetDeviceMemoryUsage();
            free[choice.Device] = Math.Max(0, after.FreeBytes);
            cached[choice.Device] = cache.ResidentBytes;
            Logs.Info($"[Qwen4ImageTower] {names[choice.Device]} had {freeBefore >> 20} MB free for the encode "
                + $"(the tower asks {_needBytes >> 20} MB, its upload {target >> 20} MB); the expert cache gave back "
                + $"{reclaim.GaveBytes >> 20} MB in {reclaim.Trims} trim(s) (its budget is unchanged and it refills after). "
                + $"Pool before the evictions: {before.Describe()}. After: {after.Describe()}.");
            // Refused only when the driver holds less than the weights, below which the upload cannot succeed. The upload's pool growth can need more
            // than the weight bytes, so an upload that finds between the two fails as it does on main (Release, then rethrow).
            // A streamed upload also takes the pool's holes, so the room the weights can use is the driver's free memory plus those holes.
            long holesAfter = streaming is null ? 0 : PoolHoles(after);
            if (free[choice.Device] + holesAfter < _weightBytes) throw new NotSupportedException(NoRoomMessage(_weightBytes, names, free, cached));
        }
        Logs.Info($"[Qwen4ImageTower] Encoding on {names[choice.Device]} ({free[choice.Device] >> 20} MB free, the tower needs {_needBytes >> 20} MB).");
        long freeBeforeUpload = device.Backend.GetDeviceMemoryUsage().FreeBytes;
        try
        {
            if (streaming is null)
            {
                device.Backend.PreloadWeights(_encoder!.DeviceWeights);
            }
            else
            {
                streaming.AwaitWeights(streaming.BeginUploadAsync(_encoder!.DeviceWeights));
            }
        }
        catch
        {
            Logs.Info($"[Qwen4ImageTower] The upload of {_weightCount} tensors ({_weightBytes >> 20} MB) stopped with "
                + $"{device.Backend.GetDeviceMemoryUsage().FreeBytes >> 20} MB free, from {freeBeforeUpload >> 20} MB before it.");
            Release(device, "the upload failed");
            throw;
        }
        long freeAfterUpload = device.Backend.GetDeviceMemoryUsage().FreeBytes;
        long overhead = freeBeforeUpload - freeAfterUpload - _weightBytes;
        Logs.Info($"[Qwen4ImageTower] Uploaded {_weightCount} tensors, {_weightBytes >> 20} MB, on {names[choice.Device]}: the driver's free memory "
            + $"went {freeBeforeUpload >> 20} → {freeAfterUpload >> 20} MB, {overhead >> 20} MB beyond the weights (negative when the pool's holes "
            + "served part of the upload).");
        return (device, choice.TrimBytes > 0);
    }

    /// <summary>Keeps the tower on the device when the reserve stays free beside it and no cache gave room for it; frees it otherwise.</summary>
    private void AfterEncode(Device device, bool trimmed)
    {
        if (device.Backend.Device.IsCpu) return;
        device.Backend.TrimMemoryPool();
        long free = device.Backend.GetDeviceMemoryUsage().FreeBytes;
        long growth = device.Offload is { } offload ? Math.Max(0, offload.CacheBase.BudgetBytes - offload.CacheBase.ResidentBytes) : 0;
        if (!trimmed && Keeps(free, growth))
        {
            _resident = device;
            Logs.Info($"[Qwen4ImageTower] The tower stays on {device.Backend.Device}: {free >> 20} MB free with it loaded, "
                + $"{growth >> 20} MB of that kept for the expert cache.");
            return;
        }
        Release(device, trimmed ? "an expert cache gave room for it"
            : $"{free >> 20} MB free with it loaded leaves less than the {TextPlacementPlanner.ReserveBytes >> 20} MB reserve beside {growth >> 20} MB of expert cache growth");
    }

    /// <summary>Frees the tower's device copies on <paramref name="device"/>.</summary>
    private void Release(Device device, string why)
    {
        _resident = null;
        if (device.Backend.Device.IsCpu || _encoder is null) return;
        if (device.Backend.StreamingCache is { } streaming)
        {
            // EvictAsync frees on the compute stream; DrainAndReleasePool waits for it, then returns the pool's free blocks to the driver.
            streaming.EvictAsync(_encoder.DeviceWeights);
            streaming.DrainAndReleasePool();
        }
        else
        {
            device.Backend.FreeWeights(_encoder.DeviceWeights);
            device.Backend.TrimMemoryPool();
        }
        Logs.Info($"[Qwen4ImageTower] Freed the tower on {device.Backend.Device}: {why}.");
    }

    /// <summary>A device the tower may run on, with the expert offload whose cache lives there.</summary>
    internal sealed record Device(IBackend Backend, MoeExpertOffload? Offload);

    /// <summary>The encoding device's index (-1 for none) and the expert bytes its cache must give back first.</summary>
    internal readonly record struct Choice(int Device, long TrimBytes);

    /// <summary>What <see cref="ReclaimDriverRoom"/> did: the expert bytes evicted, the driver's free bytes after the last trim,
    /// and the trims taken.</summary>
    internal readonly record struct Reclaim(long GaveBytes, long FreeBytes, int Trims);
}
