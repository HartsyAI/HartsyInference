using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>The runtime owns the reservation under its generation lock. Each opening owns fresh codec
/// state. Only the first opening uploads weights. Frame activation has a separate admission check.</summary>
internal sealed class LiveMusicDeviceWindow(IBackend backend, CancellationToken cancel)
{
    private MemoryReservation? _reservation;
    private long _upload;

    // Only the CUDA guard can decline individual explicit preloads and transfer those weights on use.
    internal static long StreamingHeadroom(bool cuda, MemoryPolicy memory) =>
        cuda && memory.AllowsCpuOffload && memory.AllowFallback != false && GpuTransferHelper.OvercommitGuardActive
            ? EngineKnobs.PreloadHeadroomMb.Value << 20 : 0;

    internal static long UploadBytes(AudioLoadProfile profile, bool cached, long? room, long headroom)
    {
        if (cached) return 0;
        if (headroom <= 0 || room is null) return profile.DeviceWeightBytes;
        return Math.Min(profile.DeviceWeightBytes, Math.Max(0, room.Value - Math.Max(headroom, profile.DeviceHistoryReserveBytes)));
    }

    internal static MemoryFit Preview(MemoryFit host, AudioLoadProfile profile, long? available, long headroom)
    {
        if (host.Audio is not { } plan || host.Verdict == MemoryFitVerdict.Infeasible) return host;
        long? room = MemoryReservation.Available(plan.Device, available);
        long upload = UploadBytes(profile, plan.Cached, room, headroom);
        long required = checked(upload + profile.DeviceHistoryReserveBytes);
        plan = plan with
        {
            AvailableDeviceBytes = room,
            RequiredDeviceBytes = required,
            DeviceWeightBytes = profile.DeviceWeightBytes,
            ReservedDeviceBytes = profile.DeviceHistoryReserveBytes,
        };
        string reason = host.Reason;
        if (room is long free && required > free)
        {
            MemoryClaim claim = new(plan.Device, required, available);
            return host with
            {
                Verdict = MemoryFitVerdict.Infeasible,
                Reason = MemoryReservation.Refusal(claim, free, available.GetValueOrDefault() - free).Message,
                Audio = plan,
            };
        }
        if (!room.HasValue) reason += " Available device memory is unknown.";
        else if (!plan.Cached && upload < profile.DeviceWeightBytes)
            reason += $" Preloading up to {MemoryReservation.Size(upload)}. Other weights transfer on use.";
        return host with { Audio = plan, Reason = reason };
    }

    internal static long? Free(IBackend backend)
    {
        (long free, long total) = AudioRuntime.SafeVramInfo(backend);
        return total > 0 ? Math.Clamp(free, 0, total) : null;
    }

    internal MemoryReservation Reserve(AudioLoadProfile profile, bool cached, long headroom)
    {
        long? free = Free(backend);
        long? room = MemoryReservation.Available(backend.DeviceKey, free);
        _upload = UploadBytes(profile, cached, room, headroom);
        if (!cached && _upload < profile.DeviceWeightBytes)
            Logs.Warning($"[LiveMusic] Limited free memory on {backend.DeviceKey}. Preloading up to {MemoryReservation.Size(_upload)}."
                + " Remaining weights transfer on use, which can slow each frame.");
        _reservation = MemoryReservation.Acquire([new MemoryClaim(backend.DeviceKey, checked(_upload + profile.DeviceHistoryReserveBytes), free)], cancel);
        return _reservation;
    }

    /// <summary>Preserve the original tensor list for teardown, including weights promoted on a later frame.</summary>
    internal IEnumerable<Tensor> Preload(Tensor[] weights)
    {
        cancel.ThrowIfCancellationRequested();
        if (_reservation is null) return weights;
        _reservation.Recheck(backend.DeviceKey, Free(backend));
        long remaining = _upload;
        List<Tensor> selected = [];
        foreach (Tensor tensor in weights)
        {
            long bytes = Tensor.ComputeByteSize(tensor.Shape, tensor.DType);
            if (bytes > remaining) continue;
            remaining -= bytes;
            selected.Add(tensor);
        }
        return selected;
    }

    internal void BeforeOpen()
    {
        cancel.ThrowIfCancellationRequested();
        if (_reservation is null) return;
        _reservation.Materialized(backend.DeviceKey, _upload);
        _upload = 0;
        _reservation.Recheck(backend.DeviceKey, Free(backend));
    }
}
