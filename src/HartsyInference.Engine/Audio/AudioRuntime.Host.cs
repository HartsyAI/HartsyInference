using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

internal sealed partial class AudioRuntime
{
    private readonly HashSet<string> _retained = new(StringComparer.Ordinal);

    /// <summary>Only private weights of other idle runners can justify an automatic host switch.
    /// Mappings, load scratch, per-request caches and device bytes do not count. Called under the generation lock.</summary>
    private IEnumerable<(AudioJob Job, long Bytes)> IdleHostWeights(AudioJob incoming)
    {
        if (incoming.Memory?.Retention == "keep" || incoming.Memory?.AllowFallback == false) yield break;
        foreach (IAudioRunnerCache cache in _caches)
        {
            foreach (string key in cache.ResidentKeys)
            {
                AudioJob candidate = new(cache, key);
                if (candidate.ModelKey == incoming.ModelKey || _retained.Contains(candidate.ModelKey) || cache.IsPinned(key))
                    continue;
                if (_residentProfiles.TryGetValue(candidate.ModelKey, out AudioLoadProfile? profile) && profile.MaterializedBytes > 0)
                    yield return (candidate, profile.MaterializedBytes);
            }
        }
    }

    internal static long HostDeficit(long required, long? room, long? commit, (long Host, long Commit) pending)
    {
        static long Missing(long required, long? available, long pending) => available is long free
            ? Math.Max(0, checked(required + pending) - free) : 0;
        return Math.Max(Missing(required, room, pending.Host), Missing(required, commit, pending.Commit));
    }

    /// <summary>Recover only before the first allocation. A possible release never counts as observed room.</summary>
    private void BeginHostWindow(AudioHostWindow window, AudioJob job, AudioLoadProfile? profile, bool resident,
        CancellationToken cancel)
    {
        void Admit() => window.Begin(profile, resident, actual => _residentProfiles[job.ModelKey] = actual, cancel);
        try
        {
            Admit();
        }
        catch (OutOfHostMemoryException refused) when (profile is not null && job.Memory?.AllowFallback != false
            && job.Memory?.Retention != "keep" && !cancel.IsCancellationRequested)
        {
            HostMemoryReading before = window.ReadHost();
            long deficit = HostDeficit(refused.RequiredBytes, before.LoadRoom(true), before.AvailableCommitBytes,
                MemoryReservation.PendingHost());
            if (deficit > 0)
            {
                List<(AudioJob Job, long Bytes)> idle = IdleHostWeights(job).OrderByDescending(static item => item.Bytes)
                    .ThenBy(static item => item.Job.ModelKey, StringComparer.Ordinal).ToList();
                if (idle.Sum(static item => item.Bytes) < deficit) throw;
                // Minimize the number of cold reloads. Prefer the smallest single sufficient runner.
                long needed = deficit;
                while (needed > 0 && idle.Count > 0)
                {
                    int index = idle.FindLastIndex(item => item.Bytes >= needed);
                    if (index < 0) index = 0;
                    (AudioJob other, long bytes) = idle[index];
                    idle.RemoveAt(index);
                    cancel.ThrowIfCancellationRequested();
                    if (!other.Cache.UnloadIfUnpinned(other.Key)) continue;
                    _residentProfiles.Remove(other.ModelKey);
                    _residentWeights.Remove(other.ModelKey);
                    needed -= bytes;
                }
                if (needed > 0) throw;
                HostMemoryReading after = window.ReadHost();
                Logs.Verbose($"[Audio] Idle switch released an estimated {deficit - needed} private bytes. "
                    + $"Free RAM changed by {after.LoadRoom(true) - before.LoadRoom(true)} bytes, "
                    + $"commit by {after.AvailableCommitBytes - before.AvailableCommitBytes} bytes.");
            }
            // A fresh atomic reservation is mandatory even when the measured release matched the forecast.
            Admit();
        }
    }
}
