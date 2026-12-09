using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;

namespace HartsyInference.Video.Pipelines;

/// <summary>What one chain segment needs beside the DiT while the DiT stays on the device after its denoise.</summary>
/// <param name="DecodeReserveBytes">This segment's video and audio decodes: the decoder weights that are not already
/// resident plus the decode's own peak.</param>
/// <param name="NextConditioningBytes">The next segment's conditioning: the encoder weights plus the carried tail's
/// encode. Zero on the final segment.</param>
/// <param name="DenoiseFloorBytes">The activation floor of this segment's denoise. A kept DiT must not need more beside
/// it than the denoise already needed beside it, so keeping it cannot raise the chain's peak.</param>
/// <param name="KeepAfter">Whether a resident DiT may stay after this segment. False on the final segment, which frees it
/// exactly as a single generation does.</param>
public readonly record struct MiniMaxH3SegmentNeeds(long DecodeReserveBytes, long NextConditioningBytes,
    long DenoiseFloorBytes, bool KeepAfter);

/// <summary>DiT residency across the segments of one chain: one keep-or-release decision after each segment's denoise,
/// counted against what runs beside the DiT until the next segment's denoise. Without one,
/// <see cref="MiniMaxH3Pipeline.Generate"/> runs today's lifecycle unchanged.</summary>
/// <remarks><para>Two paths reach the decision. A preloaded DiT is freed after every denoise today and preloaded again by
/// the next segment; here it stays when the reserve fits (<see cref="MiniMaxH3SegmentNeeds"/>), so the next preload is a
/// cache hit. A streamed DiT (too large to preload, or its preload did not fit) leaves the copies the backend cached on
/// its own on the device today, uncounted, into the next segment's encodes and decode; here they are released when the
/// same reserve does not fit.</para>
/// <para>The owner disposes it on every exit (success, fault, cancellation, refusal), which releases whatever is kept.</para></remarks>
public sealed class MiniMaxH3ChainResidency : IDisposable
{
    private readonly MiniMaxH3Pipeline _pipeline;
    private readonly Func<IBackend, long> _freeBytes;
    private bool _disposed;

    internal MiniMaxH3ChainResidency(MiniMaxH3Pipeline pipeline, Func<IBackend, long>? freeBytes)
    {
        _pipeline = pipeline;
        _freeBytes = freeBytes ?? MeasureFree;
    }

    /// <summary>The current segment's needs, set by the caller before each <see cref="MiniMaxH3Pipeline.Generate"/>.</summary>
    public MiniMaxH3SegmentNeeds Needs { get; set; }

    /// <summary>The DiT's device copies are held across the segment boundary: a preloaded DiT, or a streamed DiT's cached copies.</summary>
    public bool Kept { get; private set; }

    /// <summary>A preloaded DiT is held whole, so free memory already excludes every DiT weight. False for a streamed DiT's cached
    /// copies, which are some unknown part of it.</summary>
    public bool KeptResident => Kept && _keptPreloaded;

    private bool _keptPreloaded;

    /// <summary>Preloads that started from a DiT not already on the device: one for a chain that kept it throughout.</summary>
    public int TransformerUploads { get; private set; }

    /// <summary>Segment boundaries the DiT was held across.</summary>
    public int Keeps { get; private set; }

    /// <summary>Releases this residency made (a reserve that did not fit, a text encode, the chain's end).</summary>
    public int Releases { get; private set; }

    /// <summary>Notes a <see cref="MiniMaxH3Pipeline"/> preload. Counted only when the DiT was not already kept.</summary>
    internal void NotePreload(bool uploaded)
    {
        if (uploaded && !Kept)
        {
            TransformerUploads++;
        }
    }

    /// <summary>The decision after a denoise. Returns true when the DiT stays; false when the caller frees a preloaded DiT
    /// as today. A streamed DiT's cached copies are released here when the reserve does not fit.</summary>
    internal bool DecideAfterDenoise(bool preloaded)
    {
        MiniMaxH3SegmentNeeds needs = Needs;
        long need = Math.Max(needs.DecodeReserveBytes, needs.KeepAfter ? needs.NextConditioningBytes : 0);
        if (preloaded)
        {
            if (!needs.KeepAfter)
            {
                Kept = false;
                return false;
            }
            // When the decodes and encodes run on a device that holds no part of the DiT, they add nothing beside it.
            if (Contended && need > needs.DenoiseFloorBytes)
            {
                Log($"freeing the DiT: the next work needs {Mb(need)} beside it, more than this denoise's floor of "
                    + $"{Mb(needs.DenoiseFloorBytes)}, so keeping it would raise the peak.");
                Kept = false;
                return false;
            }
        }
        long free = FreeBeside();
        if (free >= need)
        {
            Kept = true;
            _keptPreloaded = preloaded;
            Keeps++;
            Log($"keeping the DiT {(preloaded ? "resident" : "cached copies")}: {Mb(free)} free beside it covers the "
                + $"next {Mb(need)}.");
            return true;
        }
        Log($"releasing the DiT: {Mb(free)} free beside it, the next work needs {Mb(need)}.");
        Kept = false;
        if (!preloaded)
        {
            ReleaseNow();
        }
        return false;
    }

    /// <summary>Releases the kept DiT when less than <paramref name="bytes"/> is free beside it, before conditioning.</summary>
    public void EnsureRoom(long bytes)
    {
        if (Kept && FreeBeside() < bytes)
        {
            Release();
        }
    }

    /// <summary>Releases the kept DiT, as before a text encode that runs on the DiT's device.</summary>
    public void Release()
    {
        if (!Kept)
        {
            return;
        }
        Kept = false;
        ReleaseNow();
    }

    /// <summary>Releases every DiT copy on the device. A preloaded DiT the final segment already freed costs nothing more;
    /// a streamed DiT's cached copies, which today outlive the chain, go too.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        Kept = false;
        ReleaseNow();
    }

    private void ReleaseNow()
    {
        Releases++;
        _pipeline.ReleaseTransformerWeights();
    }

    /// <summary>Free memory where the decodes and the encodes run, or <see cref="long.MaxValue"/> when that device holds
    /// no part of the DiT (nothing competes) or reports no free count (the CPU).</summary>
    private long FreeBeside()
    {
        if (!Contended)
        {
            return long.MaxValue;
        }
        long free = _freeBytes(_pipeline.VaeBackend);
        return free <= 0 ? long.MaxValue : free;
    }

    /// <summary>The decodes and encodes run on a device that holds part of the DiT.</summary>
    private bool Contended => ReferenceEquals(_pipeline.VaeBackend, _pipeline.PrimaryBackend)
        || ReferenceEquals(_pipeline.VaeBackend, _pipeline.DitShardBackend);

    private static long MeasureFree(IBackend backend)
    {
        backend.TrimMemoryPool();
        return backend.GetVramInfo().FreeBytes;
    }

    private static string Mb(long bytes) => bytes == long.MaxValue ? "unbounded" : $"{bytes >> 20} MB";

    private static void Log(string message) => Logs.Info("[MiniMaxH3] Chain residency: " + message);
}
