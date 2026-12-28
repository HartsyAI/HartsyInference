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
/// stage-0 card first, where the rows are spliced). On a streaming backend (CUDA) without room, the tower reserves its room once: the
/// expert cache's budget is lowered to where its trim leaves the cache (by what the tower needs, or more), the weights are uploaded, and the
/// tower stays resident, so later images need neither an upload nor a trim. The cache's refills stay within the lowered budget, so they never
/// grow back into that room. A tower that fits without a trim stays only while the planner's reserve
/// (<see cref="TextPlacementPlanner.ReserveBytes"/>) stays free beside it. Any other backend trims the cache for one encode and frees the tower
/// after it. A reservation is given back once no image has come for <see cref="IdleReleaseAfter"/>: the tower is freed, the cache's budget and its
/// host-copy cap return, and the cache refills. The next image reserves again. Not thread-safe: the caller holds the slot lock.
/// </summary>
internal sealed class Qwen4ImageTower : IDisposable
{
    /// <summary>How long no image may come before a reservation is given back. A text-only request after it releases the reservation before it
    /// generates, so the cache refills into the room; quick alternation of images and text keeps the reservation. Nothing releases it on a
    /// timer, so a reservation can outlive the last image until a text request arrives.</summary>
    internal static readonly TimeSpan IdleReleaseAfter = TimeSpan.FromSeconds(60);

    private readonly IReadOnlyList<Device> _devices;
    private readonly Func<DateTime> _clock;
    private Qwen3VlEncoder? _encoder;
    private Device? _resident;
    private DateTime _lastImage;
    private long _needBytes = -1;
    private long _weightBytes = -1;
    private long _reservedBytes;
    private int _weightCount, _disposed;

    /// <summary>What a streamed tower upload takes beyond its weights' bytes: 159 MB, measured on the A40. The retry adds it to the weights when it
    /// sizes its reservation. A heuristic: whether the upload then fits depends on the pool's layout, not on this size.</summary>
    internal const long UploadOverheadBytes = 160L << 20;

    /// <summary>The smallest reservation the retry takes from the expert cache's budget. A heuristic, like
    /// <see cref="UploadOverheadBytes"/>.</summary>
    internal const long MinRetryTrimBytes = 128L << 20;

    /// <param name="mmprojPath">The Qwen3-VL sidecar.</param>
    /// <param name="devices">Where the tower may run, the stage-0 backend first, each once, with the expert offload on it when there is one.</param>
    /// <param name="clock">The time an image came and the idle release is judged against; the wall clock by default.</param>
    internal Qwen4ImageTower(string mmprojPath, IReadOnlyList<Device> devices, Func<DateTime>? clock = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(mmprojPath);
        ArgumentNullException.ThrowIfNull(devices);
        if (devices.Count == 0) throw new ArgumentException("The tower needs at least one device.", nameof(devices));
        MmprojPath = mmprojPath;
        _devices = devices;
        _clock = clock ?? (() => DateTime.UtcNow);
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
        bool resident = _resident is not null;
        (Device device, bool trimmed) = _resident is { } kept ? (kept, false) : Place();
        if (!device.Backend.Device.IsCpu) LogEncoding(device, resident ? "with the tower resident" : "after its upload");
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
        _lastImage = _clock();
        return features;
    }

    /// <summary>A capped text-only request owns the slot lock and every stage gate. A tower retained by a
    /// previous image is now idle and outside the certified text placement. Keep the host encoder for reuse.</summary>
    internal void ReleaseForCappedText()
    {
        if (_resident is { } device && !device.Backend.Device.IsCpu)
            Release(device, "the text request has a hard VRAM limit");
    }

    /// <summary>Gives back a reservation once no image has come for <see cref="IdleReleaseAfter"/>: the tower is freed, the expert cache's budget and
    /// host-copy cap return, and the cache refills on its next use. Only a reservation is released; a tower that fits beside its cache stays as it
    /// always has. Called under the slot lock and the device gate, before a text-only request generates.</summary>
    /// <returns>True when the reservation was released.</returns>
    internal bool ReleaseIfIdle()
    {
        if (_resident is not { } device || _reservedBytes == 0) return false;
        TimeSpan idle = _clock() - _lastImage;
        if (idle < IdleReleaseAfter) return false;
        Release(device, $"no image for {idle.TotalSeconds:F0} s, so the reserved room goes back to the expert cache");
        return true;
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

    /// <summary>Picks the device by its free memory now and uploads the tower there, reserving the room from an expert cache first when that is the
    /// only room.</summary>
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
        // A backend with a streaming cache (CUDA) reserves the tower's room from its expert cache once and keeps the tower. Any other backend
        // trims the cache for this encode and uploads the tower persistently, as it always has.
        IStreamingWeightCache? streaming = device.Backend.StreamingCache;
        bool trimmed = choice.TrimBytes > 0;
        if (trimmed)
        {
            if (streaming is null)
            {
                Core.Backends.Experts.ExpertCacheBase cache = device.Offload!.CacheBase;
                long gave = cache.Trim(Math.Max(0, cache.ResidentBytes - choice.TrimBytes));
                // The evicted experts went back to the stream-ordered pool; the tower's weights are allocated outside it. The trim returns only
                // pool blocks no cached expert still shares, so the driver's free bytes can stay where they were: on an A40 held to 20 GiB free
                // they did not move. The line below reports what the driver has after it.
                device.Backend.TrimMemoryPool();
                free[choice.Device] = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
                Logs.Info($"[Qwen4ImageTower] No device has {_needBytes >> 20} MB free; the expert cache on {names[choice.Device]} gave back "
                    + $"{gave >> 20} MB for the encode (its budget is unchanged and it refills after).");
            }
            else if (!ReserveRoom(device, streaming, _needBytes, choice.TrimBytes, names[choice.Device],
                $"No device has {_needBytes >> 20} MB free, so the tower reserves its room"))
            {
                // At the floor a trim is never made without a reservation: the refill would take the room back, so the image is refused instead.
                throw new NotSupportedException(NoRoomMessage(_needBytes, names, free, cached)
                    + " The expert cache is at its floor, so it cannot reserve room for the tower.");
            }
        }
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
        return (device, trimmed);
    }

    /// <summary>Lowers the expert cache's budget by <paramref name="bytes"/> and trims the cache so that it gives back at least
    /// <paramref name="shortfall"/>, the room the tower takes now, so the room is real even when the cache holds less than its budget. The budget and
    /// the trim both end at the lower of the budget less the bytes and the residency less the shortfall (and never below the floor), so the cache's
    /// refills cannot grow into the room the tower takes. The pool is drained after the trim, so the freed blocks reach the driver before the upload.
    /// The reduction is recorded, and <see cref="RestoreReserve"/> returns all of it when the tower is released.</summary>
    /// <returns>False, with nothing changed, when the budget is already at the planner's floor: nothing can be reserved there, so nothing is
    /// trimmed.</returns>
    private bool ReserveRoom(Device device, IStreamingWeightCache streaming, long bytes, long shortfall, string name, string why)
    {
        Core.Backends.Experts.ExpertCacheBase cache = device.Offload!.CacheBase;
        long budget = cache.BudgetBytes;
        long floor = TextPlacementPlanner.MinExpertBudgetBytes;
        // The budget ends where the trim leaves the cache: the lower of the budget less the tower's bytes and the residency less the shortfall.
        // A budget left above that would let refills grow into the room the tower's activations need, when the cache had headroom.
        long lowered = Math.Max(Math.Min(budget, floor), Math.Min(budget - bytes, cache.ResidentBytes - shortfall));
        long reserved = budget - lowered;
        if (reserved == 0)
        {
            Logs.Info($"[Qwen4ImageTower] {why} on {name}, but the expert cache's budget is already at its {floor >> 20} MB floor, so nothing is "
                + "reserved and nothing is trimmed.");
            return false;
        }
        cache.SetBudget(lowered);
        RefreshHostCopies(device);
        long gave = cache.Trim(lowered);
        _reservedBytes += reserved;
        streaming.DrainAndReleasePool();
        DeviceMemoryUsage after = device.Backend.GetDeviceMemoryUsage();
        Logs.Info($"[Qwen4ImageTower] {why} on {name}: the expert cache's budget comes down from {budget >> 20} MB to {lowered >> 20} MB "
            + $"({reserved >> 20} MB reserved for the tower), and the cache gave back {gave >> 20} MB. After: {after.Describe()}.");
        if (gave < shortfall)
        {
            Logs.Warning($"[Qwen4ImageTower] The expert cache on {name} gave back {gave >> 20} MB, under the {shortfall >> 20} MB shortfall; "
                + "the upload may run out of memory (pinned experts are not evicted).");
        }
        return true;
    }

    /// <summary>Returns the budget <see cref="ReserveRoom"/> took from the device's expert cache. The cache refills up to the restored budget on its
    /// next use, and its host-copy cap follows the budget back.</summary>
    private void RestoreReserve(Device device)
    {
        if (_reservedBytes == 0) return;
        if (device.Offload is { } offload)
        {
            offload.CacheBase.SetBudget(offload.CacheBase.BudgetBytes + _reservedBytes);
            RefreshHostCopies(device);
        }
        _reservedBytes = 0;
    }

    /// <summary>Recomputes the expert offload's automatic miss host-copy cap for the budget it has now. A reservation lowers the budget, so more
    /// experts miss and need copies; a release raises it back.</summary>
    private static void RefreshHostCopies(Device device) => device.RefreshHostCopies?.Invoke();

    /// <summary>Uploads the tower through the streaming cache, from the stream-ordered pool, and logs the driver's free memory across it. When the
    /// upload runs out of memory it is released, and <see cref="RetryStreamedUpload"/> reserves more room and uploads once more.</summary>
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

    /// <summary>The retry after a streamed upload ran out of memory: the expert cache's budget comes down by the shortfall, the weights plus
    /// <see cref="UploadOverheadBytes"/> less the driver's free memory now, and at least <see cref="MinRetryTrimBytes"/>. The pool is drained after
    /// the trim, and the upload runs once more. A second failure, or a device with no expert cache to reserve from, refuses by name.</summary>
    private void RetryStreamedUpload(Device device, IStreamingWeightCache streaming, string name)
    {
        long freeAfterRelease = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
        if (device.Offload is null)
            throw new NotSupportedException(NoRoomMessage(_needBytes, [name], [freeAfterRelease], [0L])
                + " The upload ran out of memory, and this device has no expert cache to give back.");
        long shortfall = Math.Max(MinRetryTrimBytes, _weightBytes + UploadOverheadBytes - freeAfterRelease);
        if (!ReserveRoom(device, streaming, shortfall, shortfall, name,
            $"The retry, with {freeAfterRelease >> 20} MB driver free after the release, reserves {shortfall >> 20} MB"))
        {
            throw new NotSupportedException(NoRoomMessage(_needBytes, [name], [freeAfterRelease], [device.Offload.CacheBase.ResidentBytes])
                + " The upload ran out of memory, and the expert cache is at its floor, so it cannot reserve more room.");
        }
        long freeNow = Math.Max(0, device.Backend.GetDeviceMemoryUsage().FreeBytes);
        long cachedNow = device.Offload.CacheBase.ResidentBytes;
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

    /// <summary>Logs one image's device state: the driver's free memory, the pool, the weights and activations, and the expert cache's bytes
    /// against its budget.</summary>
    private void LogEncoding(Device device, string how)
    {
        string cache = device.Offload is { } offload
            ? $"; the expert cache holds {offload.CacheBase.ResidentBytes >> 20} MB of a {offload.CacheBase.BudgetBytes >> 20} MB budget"
            : string.Empty;
        Logs.Info($"[Qwen4ImageTower] Encoding on {device.Backend.Device} {how}: {device.Backend.GetDeviceMemoryUsage().Describe()}{cache}.");
    }

    /// <summary>Keeps the tower on the device when it reserved its room from the expert cache, or when the reserve stays free beside it and no
    /// cache gave room for it; frees it otherwise.</summary>
    private void AfterEncode(Device device, bool trimmed)
    {
        if (device.Backend.Device.IsCpu) return;
        device.Backend.TrimMemoryPool();
        long free = device.Backend.GetDeviceMemoryUsage().FreeBytes;
        long growth = device.Offload is { } offload ? Math.Max(0, offload.CacheBase.BudgetBytes - offload.CacheBase.ResidentBytes) : 0;
        if (_reservedBytes > 0 || (!trimmed && Keeps(free, growth)))
        {
            _resident = device;
            string reserve = _reservedBytes > 0 ? $", and {_reservedBytes >> 20} MB of its budget reserved for it" : string.Empty;
            Logs.Info($"[Qwen4ImageTower] The tower stays on {device.Backend.Device}: {free >> 20} MB free with it loaded, "
                + $"{growth >> 20} MB of that kept for the expert cache{reserve}.");
            return;
        }
        Release(device, trimmed ? "an expert cache gave room for it"
            : $"{free >> 20} MB free with it loaded leaves less than the {TextPlacementPlanner.ReserveBytes >> 20} MB reserve beside {growth >> 20} MB of expert cache growth");
    }

    /// <summary>Frees the tower's device copies on <paramref name="device"/> and returns any budget it reserved.</summary>
    private void Release(Device device, string why)
    {
        _resident = null;
        if (device.Backend.Device.IsCpu || _encoder is null)
        {
            RestoreReserve(device);
            return;
        }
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
        RestoreReserve(device);
        Logs.Info($"[Qwen4ImageTower] Freed the tower on {device.Backend.Device}: {why}.");
    }

    /// <summary>A device the tower may run on, with the expert offload whose cache lives there, and the call that recomputes that offload's miss
    /// host-copy cap after the tower changes the cache's budget (null with no offload).</summary>
    internal sealed record Device(IBackend Backend, MoeExpertOffload? Offload, Action? RefreshHostCopies = null);

    /// <summary>The encoding device's index (-1 for none) and the expert bytes its cache must give back first.</summary>
    internal readonly record struct Choice(int Device, long TrimBytes);
}
