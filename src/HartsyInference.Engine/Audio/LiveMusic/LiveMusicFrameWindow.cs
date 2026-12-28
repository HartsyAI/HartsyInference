using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>Per-stream persistent storage allocated on first use. Histories already have host buffers at open.
/// CUDA allocates the rings directly on device. Vulkan uploads the lazy host tensors on the first write.</summary>
internal readonly record struct LiveMusicFrameWindow(long HostBytes, long DeviceBytes)
{
    internal static LiveMusicFrameWindow For(AudioLoadProfile? profile, bool gpu, bool cuda)
    {
        if (profile is not { FirstFrameCacheBytes: > 0 }) return default;
        long cache = profile.FirstFrameCacheBytes;
        return new(cuda ? 0 : cache, gpu ? checked(cache + profile.DeviceHistoryReserveBytes) : 0);
    }

    /// <summary>Claim every affected pool together, under the device gate. Recheck while the claims are visible
    /// so a concurrent load cannot spend the same room. A refusal leaves the stream unstarted.</summary>
    internal MemoryReservation Reserve(Func<HostMemoryReading> probe, string device, Func<long?> free, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        MemoryReservation? reservation = null;
        try
        {
            List<MemoryClaim> claims = [];
            if (HostBytes > 0)
            {
                HostMemoryReading host = probe();
                claims.Add(new("host", HostBytes, host.LoadRoom(allowStorage: true)));
                claims.Add(new("commit", HostBytes, host.AvailableCommitBytes));
            }
            if (DeviceBytes > 0) claims.Add(new(device, DeviceBytes, free()));
            reservation = MemoryReservation.Acquire(claims, cancel);
            if (HostBytes > 0) reservation.RecheckHost(probe, cancel);
            if (DeviceBytes > 0) reservation.Recheck(device, free());
            cancel.ThrowIfCancellationRequested();
            MemoryReservation result = reservation;
            reservation = null;
            return result;
        }
        catch (OutOfHostMemoryException error) when (error.AvailableBytes.HasValue)
        {
            throw new OutOfHostMemoryException($"Live music first frame: {error.Message}", error.RequiredBytes,
                error.TotalBytes, error.AvailableBytes.Value) { BlockedByReservation = error.BlockedByReservation };
        }
        catch (OutOfVramException error) when (error.IsAdmissionRefusal)
        {
            throw new OutOfVramException($"Live music first frame: {error.Message}", error.RequestedBytes, error.AvailableBytes);
        }
        finally { reservation?.Dispose(); }
    }
}
