namespace HartsyInference.Cuda;

/// <summary>Process-wide counts of the driver calls a decode step is made of: kernel launches, host-to-device uploads, device-to-host
/// readbacks and stream waits. Plain counters for diagnostics and audit tests (the compute stream is driven from one thread at a time);
/// <see cref="SyncAfterLaunch"/> makes every launch wait for its kernel, so a step's time splits into kernel time and launch overhead.</summary>
internal static class DriverCounters
{
    /// <summary>Kernel launches.</summary>
    internal static long Launches;

    /// <summary>Host-to-device copies issued on a stream.</summary>
    internal static long Uploads;

    /// <summary>Device-to-host copies.</summary>
    internal static long Readbacks;

    /// <summary>Stream synchronizations.</summary>
    internal static long StreamSyncs;

    /// <summary>When set, every launch is followed by a wait on its stream.</summary>
    internal static bool SyncAfterLaunch;

    /// <summary>The four counts, in the order launches, uploads, readbacks, stream syncs.</summary>
    internal static (long Launches, long Uploads, long Readbacks, long StreamSyncs) Snapshot() => (Launches, Uploads, Readbacks, StreamSyncs);
}
