using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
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
/// (<see cref="TextPlacementPlanner.ReserveBytes"/>) free beside it. When no device has room, an expert cache on one of them gives the
/// bytes back through <see cref="Core.Backends.Experts.ExpertCacheBase.Trim"/> for the encode, and the tower is freed right after it, so
/// the cache refills within its unchanged budget. Not thread-safe: the caller holds the slot lock.
/// </summary>
internal sealed class Qwen4ImageTower : IDisposable
{
    private readonly IReadOnlyList<Device> _devices;
    private Qwen3VlEncoder? _encoder;
    private Device? _resident;
    private long _needBytes = -1;
    private long _weightBytes = -1;
    private int _weightCount, _disposed;

    /// <summary>What a streamed tower upload takes beyond its weights' bytes: 159 MB, measured on the A40 as the driver's free memory the persistent
    /// upload used beyond the weights. The retry trims the expert cache by this much on top of the weights.</summary>
    internal const long UploadOverheadBytes = 160L << 20;

    /// <summary>The smallest step the retry's expert trim evicts: a trim frees the driver little for a while, so the step stays this size
    /// at least.</summary>
    internal const long MinRetryTrimBytes = 128L << 20;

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
    /// <exception cref="NotSupportedException">No device has room for the tower, even after an expert cache gives back what it holds, or a streamed
    /// upload ran out of memory again on the retry.</exception>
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

    /// <summary>The tower's device weights: the tensors <see cref="Qwen3VlEncoder.DeviceWeights"/> uploads, and their bytes at device size.</summary>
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
        // A backend with a streaming cache (CUDA) uploads the tower from its stream-ordered pool, beside the holes an expert trim leaves. Any other
        // backend trims the cache once and uploads the tower persistently, as it always has.
        IStreamingWeightCache? streaming = device.Backend.StreamingCache;
        if (choice.TrimBytes > 0)
        {
            Core.Backends.Experts.ExpertCacheBase cache = device.Offload!.CacheBase;
            if (streaming is null)
            {
                long gave = cache.Trim(Math.Max(0, cache.ResidentBytes - choice.TrimBytes));
                // The evicted experts went back to the stream-ordered pool; the tower's weights are allocated outside it. The trim returns only
                // pool blocks no cached expert still shares, so the driver's free bytes can stay where they were: on an A40 held to 20 GiB free
                // they did not move. The line below reports what the driver has after it.
                device.Backend.TrimMemoryPool();
                free[choice.Device] = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
                Logs.Info($"[Qwen4ImageTower] No device has {_needBytes >> 20} MB free; the expert cache on {names[choice.Device]} gave back "
                    + $"{gave >> 20} MB for the encode (its budget is unchanged and it refills after).");
            }
            else
            {
                free[choice.Device] = TrimForStreamedUpload(device, cache, choice.TrimBytes, names[choice.Device]);
            }
        }
        Logs.Info($"[Qwen4ImageTower] Encoding on {names[choice.Device]} ({free[choice.Device] >> 20} MB free, the tower needs {_needBytes >> 20} MB).");
        try
        {
            if (streaming is null) device.Backend.PreloadWeights(_encoder!.DeviceWeights);
            else UploadStreamed(device, streaming, names[choice.Device]);
        }
        catch
        {
            Release(device, "the upload failed");
            throw;
        }
        return (device, choice.TrimBytes > 0);
    }

    /// <summary>On a streaming backend the trim gives the pool the holes the streamed upload and the activations need: the shortfall of the pool's
    /// holes against <paramref name="trimBytes"/>, evicted once. The evicted experts' frees are queued on the compute stream, and the pool counts
    /// them as used until they run, so the backend is synced before the pool is read. The pool is not trimmed, so the holes stay for the upload.
    /// Returns the driver's free bytes after the trim.</summary>
    private long TrimForStreamedUpload(Device device, Core.Backends.Experts.ExpertCacheBase cache, long trimBytes, string name)
    {
        DeviceMemoryUsage before = device.Backend.GetDeviceMemoryUsage();
        long holesShort = Math.Max(0, trimBytes - PoolHoles(before));
        long gave = holesShort > 0 ? cache.Trim(Math.Max(0, cache.ResidentBytes - holesShort)) : 0;
        device.Backend.Sync();
        DeviceMemoryUsage after = device.Backend.GetDeviceMemoryUsage();
        Logs.Info($"[Qwen4ImageTower] No device has {_needBytes >> 20} MB free; the expert cache on {name} gave back {gave >> 20} MB for the encode "
            + $"(its budget is unchanged and it refills after). Pool before the evictions: {before.Describe()}. After: {after.Describe()}.");
        return Math.Max(0, after.FreeBytes);
    }

    /// <summary>Uploads the tower through the streaming cache, from the stream-ordered pool, and logs the driver's free memory across it. The first
    /// attempt counts the pool's holes, as the trim before it did. When it runs out of memory it is released, and the retry trims the expert cache
    /// by the driver's shortfall with no holes counted, then uploads once more; a second failure refuses by name.</summary>
    private void UploadStreamed(Device device, IStreamingWeightCache streaming, string name)
    {
        DeviceMemoryUsage firstUsage = device.Backend.GetDeviceMemoryUsage();
        try
        {
            streaming.AwaitWeights(streaming.BeginUploadAsync(_encoder!.DeviceWeights));
            LogUploaded(device, name, firstUsage.FreeBytes, retried: false);
        }
        catch (OutOfVramException first)
        {
            long firstFree = Math.Max(0, firstUsage.FreeBytes);
            Logs.Info($"[Qwen4ImageTower] The first upload on {name} ran out of memory with {firstFree >> 20} MB driver free and "
                + $"{PoolHoles(firstUsage) >> 20} MB of pool holes; the tower needs {_weightBytes >> 20} MB ({first.Message}). "
                + "Releasing it and retrying once.");
            streaming.EvictAsync(_encoder!.DeviceWeights);
            streaming.DrainAndReleasePool();
            RetryStreamedUpload(device, streaming, name);
        }
    }

    /// <summary>The retry after a streamed upload ran out of memory: the expert cache gives back the driver's shortfall, the weights plus
    /// <see cref="UploadOverheadBytes"/> less the driver's free memory now, at least <see cref="MinRetryTrimBytes"/>, with no pool holes
    /// counted. The pool is drained after the trim, and the upload runs once more. A second failure, or a device with no expert cache to trim,
    /// refuses by name.</summary>
    private void RetryStreamedUpload(Device device, IStreamingWeightCache streaming, string name)
    {
        Core.Backends.Experts.ExpertCacheBase? cache = device.Offload?.CacheBase;
        long freeAfterRelease = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
        if (cache is null)
            throw new NotSupportedException(NoRoomMessage(_needBytes, [name], [freeAfterRelease], [0L])
                + " The upload ran out of memory, and this device has no expert cache to give back.");
        long trim = Math.Max(MinRetryTrimBytes, _weightBytes + UploadOverheadBytes - freeAfterRelease);
        long cachedBefore = cache.ResidentBytes;
        long gave = cache.Trim(Math.Max(0, cachedBefore - trim));
        streaming.DrainAndReleasePool();
        long freeNow = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
        long cachedNow = cache.ResidentBytes;
        Logs.Info($"[Qwen4ImageTower] Retry on {name}: {freeAfterRelease >> 20} MB driver free after the release; the expert cache gave back "
            + $"{gave >> 20} MB of a {trim >> 20} MB trim (the weights plus {UploadOverheadBytes >> 20} MB less the driver's free memory, at least "
            + $"{MinRetryTrimBytes >> 20} MB; no pool holes counted). After the trim and the pool drain: {freeNow >> 20} MB driver free, "
            + $"{cachedNow >> 20} MB of experts cached.");
        try
        {
            streaming.AwaitWeights(streaming.BeginUploadAsync(_encoder!.DeviceWeights));
        }
        catch (OutOfVramException second)
        {
            throw new NotSupportedException(NoRoomMessage(_needBytes, [name], [freeNow], [cachedNow])
                + $" The retry ran out of memory too ({second.Message}).");
        }
        LogUploaded(device, name, freeNow, retried: true);
    }

    /// <summary>Logs the tower's upload and the driver's free memory across it, from <paramref name="freeBefore"/>.</summary>
    private void LogUploaded(Device device, string name, long freeBefore, bool retried)
    {
        long freeAfter = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
        string retry = retried ? " on the retry" : string.Empty;
        Logs.Info($"[Qwen4ImageTower] Uploaded {_weightCount} tensors, {_weightBytes >> 20} MB, on {name} from the stream-ordered pool{retry}: "
            + $"the driver's free memory went {Math.Max(0, freeBefore) >> 20} → {freeAfter >> 20} MB.");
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
            // The streamed tower's tensors are pool allocations: EvictAsync frees them on the compute stream, and DrainAndReleasePool waits for
            // that, then returns the pool's free blocks to the driver.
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
}
