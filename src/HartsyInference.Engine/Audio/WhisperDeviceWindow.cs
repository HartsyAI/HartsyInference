using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>One CUDA transcription, possibly containing multiple sequential decoder or alignment
/// passes. The first pass can borrow a batch admission. Later passes need a fresh device claim.</summary>
internal sealed class WhisperDeviceWindow(IBackend backend, CancellationToken cancel) : IDisposable
{
    private MemoryReservation? _batch;
    private long _loadBytes;
    private long _includedCache;
    private long _reserve;
    private bool _capped;
    private MemoryReservation? _cache;
    private long _pending;

    /// <summary>The runtime owns the original reservation. Its explicit headroom must survive
    /// the entire request, even after the decoder has allocated its first set of caches.</summary>
    internal void Attach(MemoryReservation batch, long loadBytes, long cacheBytes, long reserve, bool capped)
    {
        _batch = batch;
        _reserve = reserve;
        _capped = capped;
        _loadBytes = loadBytes;
        _includedCache = Math.Min(cacheBytes, loadBytes);
    }

    /// <summary>Called before allocation and with zero when the decoder has published all device buffers.</summary>
    internal void Claim(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        cancel.ThrowIfCancellationRequested();
        if (bytes == 0)
        {
            // Both weight preloads have finished or switched to streaming. Never retire the
            // caller's reserve or any other device's claims.
            _batch?.Materialized(backend.DeviceKey, _loadBytes);
            _batch = null;
            _includedCache = 0;
            ReleaseCache();
            return;
        }
        long? room = ReadRoom();
        try
        {
            Reserve(bytes, room);
        }
        catch (OutOfVramException)
        {
            // A completed pass may have returned its buffers to the CUDA pool without returning
            // them to the driver. Trimming preserves the live encoder, weights and other users.
            cancel.ThrowIfCancellationRequested();
            backend.TrimMemoryPool();
            if (ReadRoom() is not long refreshed) throw;
            Reserve(bytes, refreshed);
        }
    }

    private long? ReadRoom()
    {
        (long free, long total) = AudioRuntime.SafeVramInfo(backend);
        if (total > 0) return Math.Clamp(free, 0, total);
        if (_capped) throw new NotSupportedException("The audio device stopped reporting free VRAM.");
        return null;
    }

    private void Reserve(long bytes, long? room)
    {
        cancel.ThrowIfCancellationRequested();
        if (room is long free)
            _batch?.RecheckRoom(backend.DeviceKey, free, checked(bytes + _reserve));
        bytes = Math.Max(0, bytes - _includedCache);
        if (bytes == 0) return;
        if (_cache is not null && bytes == _pending)
        {
            _cache.Recheck(backend.DeviceKey, room);
            return;
        }
        ReleaseCache();
        _cache = MemoryReservation.Acquire([new MemoryClaim(backend.DeviceKey, bytes, room)], cancel);
        _pending = bytes;
    }

    private void ReleaseCache()
    {
        _cache?.Dispose();
        _cache = null;
        _pending = 0;
    }

    public void Dispose()
    {
        ReleaseCache();
        _batch = null;
        _includedCache = 0;
    }
}
