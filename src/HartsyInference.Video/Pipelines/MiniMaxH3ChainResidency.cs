using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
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
/// <para>The reserve is an estimate. A stage that runs beside a held DiT goes through <see cref="RunBeside{T}"/>: an
/// out-of-memory error there releases the DiT, runs the stage once more, and keeps the rest of the chain on the free
/// path, so a wrong estimate costs one retried stage rather than a chain that main would have finished.</para>
/// <para>The owner disposes it on every exit (success, fault, cancellation, refusal), which releases whatever is held.</para></remarks>
public sealed class MiniMaxH3ChainResidency : IDisposable
{
    private readonly MiniMaxH3Pipeline _pipeline;
    private readonly Func<IBackend, long> _freeBytes;
    private bool _keptPreloaded;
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

    /// <summary>A preloaded DiT is held. Which of its weights are actually on the device is the pipeline's to say
    /// (<see cref="MiniMaxH3Pipeline.ResidentTransformerBytes"/>): a preload may leave some on the host.</summary>
    public bool KeptResident => Kept && _keptPreloaded;

    /// <summary>An out-of-memory error beside the held DiT sent the rest of the chain to the free path.</summary>
    public bool FellBack { get; private set; }

    /// <summary>Preloads that started from a DiT not already on the device: one for a chain that kept it throughout.</summary>
    public int TransformerUploads { get; private set; }

    /// <summary>Segment boundaries the DiT was held across.</summary>
    public int Keeps { get; private set; }

    /// <summary>Releases this residency made (a reserve that did not fit, a text encode, a fallback, the chain's end).</summary>
    public int Releases { get; private set; }

    /// <summary>Notes a <see cref="MiniMaxH3Pipeline"/> preload. Counted only when the DiT was not already kept.</summary>
    internal void NotePreload(bool uploaded)
    {
        if (uploaded && !Kept)
        {
            TransformerUploads++;
        }
    }

    /// <summary>A denoise that failed or was cancelled leaves the device as a completed chain would: the caller frees a
    /// preloaded DiT, and a streamed DiT's cached copies (whether a previous segment kept them or this denoise made them) are
    /// released here.</summary>
    internal void NoteFailedDenoise(bool preloaded)
    {
        Kept = false;
        if (!preloaded)
        {
            ReleaseNow();
        }
    }

    /// <summary>The decision after a denoise. Returns true when the DiT stays; false when the caller frees a preloaded DiT
    /// as today. A streamed DiT's cached copies are released here when the reserve does not fit, or always after a
    /// fallback.</summary>
    internal bool DecideAfterDenoise(bool preloaded)
    {
        MiniMaxH3SegmentNeeds needs = Needs;
        long need = Math.Max(needs.DecodeReserveBytes, needs.KeepAfter ? needs.NextConditioningBytes : 0);
        if (FellBack)
        {
            Kept = false;
            if (!preloaded)
            {
                ReleaseNow();
            }
            return false;
        }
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
        long wanted = WithPreloadHeadroom(need);
        if (free >= wanted)
        {
            Kept = true;
            _keptPreloaded = preloaded;
            Keeps++;
            Log($"keeping the DiT {(preloaded ? "resident" : "cached copies")}: {Mb(free)} free beside it covers the "
                + $"next {Mb(need)} plus the preload headroom.");
            return true;
        }
        Log($"releasing the DiT: {Mb(free)} free beside it, the next work needs {Mb(need)} plus the preload headroom.");
        Kept = false;
        if (!preloaded)
        {
            ReleaseNow();
        }
        return false;
    }

    /// <summary>Releases the held DiT when less than <paramref name="bytes"/> (plus the preload headroom) is free beside
    /// it, before conditioning.</summary>
    public void EnsureRoom(long bytes)
    {
        if (Kept && FreeBeside() < WithPreloadHeadroom(bytes))
        {
            Release();
        }
    }

    /// <summary>Releases the held DiT, as before a text encode that runs on the DiT's device.</summary>
    public void Release()
    {
        if (!Kept)
        {
            return;
        }
        Kept = false;
        ReleaseNow();
    }

    /// <summary>Runs <paramref name="stage"/>, which may run beside the held DiT. An <see cref="OutOfVramException"/>
    /// while the DiT is held releases it, sends the rest of the chain to the free path, runs
    /// <paramref name="reset"/> (to drop the failed attempt's partial results) and runs the stage once more. Without a
    /// residency, or with nothing held, the stage runs once as it always did.</summary>
    public static T RunBeside<T>(MiniMaxH3ChainResidency? residency, string name, Func<T> stage, Action? reset = null)
    {
        ArgumentNullException.ThrowIfNull(stage);
        if (residency is null || !residency.Kept)
        {
            return stage();
        }
        try
        {
            return stage();
        }
        catch (OutOfVramException ex) when (residency.Kept)
        {
            Logs.Warning($"[MiniMaxH3] Chain residency: the {name} ran out of memory beside the held DiT ({ex.Message}); "
                + "releasing the DiT, retrying it once, and freeing the DiT after every later segment as a single "
                + "generation does.");
            residency.FellBack = true;
            residency.Release();
            reset?.Invoke();
            return stage();
        }
    }

    /// <summary>Releases a DiT still held at the chain's end. Nothing is touched when nothing is held: a preloaded DiT the
    /// final segment freed, or a chain refused before its first segment.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        Release();
    }

    private void ReleaseNow()
    {
        Releases++;
        _pipeline.ReleaseTransformerWeights();
    }

    /// <summary><paramref name="bytes"/> plus what a weight preload leaves free on purpose (<c>vram.preloadHeadroomMb</c>):
    /// without it a decoder or encoder preload beside the held DiT is refused and its weights upload per op.</summary>
    private static long WithPreloadHeadroom(long bytes) =>
        bytes == long.MaxValue ? bytes : bytes + (Math.Max(0, EngineKnobs.PreloadHeadroomMb.Value) << 20);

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
