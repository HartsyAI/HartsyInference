using HartsyInference.Core.Logging;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    private int _reclaimingIdleModels;

    /// <inheritdoc/>
    public int ReleaseIdleModels(long minimumAvailableBytes, string? preserveModelPath = null, CancellationToken cancel = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(minimumAvailableBytes);
        cancel.ThrowIfCancellationRequested();
        // A second sweep could evict a second model while the first collection is still returning pages.
        if (minimumAvailableBytes == 0 || _slots.IsEmpty || Interlocked.Exchange(ref _reclaimingIdleModels, 1) != 0) return 0;
        try
        {
            int released = 0;
            foreach ((string key, TextDeviceSlot slot) in _slots.OrderBy(static entry => entry.Key, StringComparer.Ordinal))
            {
                if (!slot.Lock.Wait(0, cancel)) continue;
                long before;
                try
                {
                    // Even a drained scheduler can be cleaning up a sequence outside this lock and need the device gate.
                    if (slot.LoadedPath is null || slot.HasLeases || slot.Scheduler is not null || slot.SchedulerPool is not null
                        || slot.KeepUntilUnload || slot.PlannedPlacement?.AdmissionPolicy?.Retention == "keep"
                        || TextDeviceSlot.SameModelPath(slot.LoadedPath, preserveModelPath) || DeploymentUses(key)) continue;

                    if (_engine.HostMemoryProbe().AvailableBytes is not long free || free >= minimumAvailableBytes) break;
                    before = free;
                    if (!DeviceGate.TryAcquireAll([slot.Backend, .. slot.ExtraStageBackends ?? []], TimeSpan.Zero, out IDisposable gate)) continue;
                    using (gate)
                    {
                        cancel.ThrowIfCancellationRequested();
                        if (!ReleaseSlotModel(slot)) continue;
                        DisposeStageBackends(slot);
                    }
                }
                finally
                {
                    slot.Lock.Release();
                }

                // Keep both the slot and the device available during collection. No forecast credits this release.
                released++;
                CollectReleased(reclaim: true);
                cancel.ThrowIfCancellationRequested();
                if (_engine.HostMemoryProbe().AvailableBytes is not long after) break;
                Logs.Debug($"[TextService] Released idle model on {key}. Free physical RAM changed from {before:N0} to {after:N0} bytes.");
                if (after >= minimumAvailableBytes) break;
            }
            return released;
        }
        finally
        {
            Volatile.Write(ref _reclaimingIdleModels, 0);
        }
    }

    // A deployment registers its target before it can take the slot lock. Protect both sides of a pending move.
    private bool DeploymentUses(string key)
    {
        lock (_deploymentsGate)
        {
            return _deployedList.Any(record =>
                string.Equals(record.Pending?.DeviceKey, key, StringComparison.OrdinalIgnoreCase)
                || (string.Equals(record.DeviceKey, key, StringComparison.OrdinalIgnoreCase)
                    && record.State is DeploymentState.Ready or DeploymentState.Degraded or DeploymentState.Draining or DeploymentState.Loading));
        }
    }
}
