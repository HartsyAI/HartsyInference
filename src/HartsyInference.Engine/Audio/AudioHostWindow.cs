using HartsyInference.Core.Logging;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>Host audio admission under the runtime generation lock, or a single pinned call.
/// Keep immutable runner weights separate from the current speaker and utterance. Only unmaterialized
/// private allocations remain in the process ledger. Each later phase uses fresh free readings.</summary>
internal sealed class AudioHostWindow(Func<HostMemoryReading> probe, Func<AudioLoadProfile, AudioLoadProfile> project,
    bool supportsGpu = false) : IDisposable
{
    /// <summary>Only runners with a known host projection on GPU may use the same window on both backends.</summary>
    internal bool SupportsGpu => supportsGpu;

    private MemoryReservation? _reservation;
    private Action<AudioLoadProfile>? _publish;
    private CancellationToken _cancel;
    private AudioLoadProfile? _plan;
    private long _pending;
    private bool _loaded;

    internal AudioLoadProfile? Weights { get; private set; }

    /// <summary>A pinned transcriber already owns its weights. The first call and every later
    /// decoder pass still need room for their own cache.</summary>
    internal static AudioHostWindow ForDecode(Func<HostMemoryReading> probe, CancellationToken cancel) =>
        new(probe, static weights => weights) { _cancel = cancel };

    /// <summary>Measure the current room before and after reclaiming an idle runner.</summary>
    internal HostMemoryReading ReadHost() => probe();

    internal AudioLoadProfile? Project(AudioLoadProfile? weights) => weights is null ? null : project(weights);

    internal void Begin(AudioLoadProfile? weights, bool cached, Action<AudioLoadProfile>? publish, CancellationToken cancel)
    {
        _cancel = cancel;
        _loaded = cached;
        _publish = publish;
        Weights = weights;
        _plan = Project(weights);
        Claim(_plan?.RequiredHostBytes(cached) ?? 0);
    }

    /// <summary>The actual maps can differ from the preview, including a first load after acquiring missing files.</summary>
    internal void BeforeLoad(AudioLoadProfile? actual)
    {
        if (actual is null)
        {
            if (Weights is not null) throw new InvalidDataException("The speech checkpoint layout changed after admission.");
            return;
        }
        Weights = actual;
        _plan = project(actual);
        Claim(_plan.RequiredHostBytes(cached: false));
        _publish?.Invoke(actual);
    }

    /// <summary>Check the remaining allocations before the cache takes ownership of a new runner.</summary>
    internal T BeforePublish<T>(T runner) where T : IDisposable
    {
        try
        {
            Loaded();
            return runner;
        }
        catch
        {
            try
            {
                runner.Dispose();
            }
            catch (Exception error)
            {
                Logs.Warning($"[Audio] Failed to release a rejected audio runner ({error.GetType().Name}).");
            }
            throw;
        }
    }

    internal void Loaded()
    {
        if (_loaded) return;
        Claim(_plan?.RequiredHostBytes(cached: true) ?? 0);
        _loaded = true;
    }

    /// <summary>Retire completed allocations before validating what is still to come.
    /// A larger, disjoint phase must win a fresh atomic host and commit reservation before it starts.</summary>
    internal void Claim(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        _cancel.ThrowIfCancellationRequested();
        if (bytes > _pending)
        {
            _reservation?.Dispose();
            _reservation = null;
            _pending = 0;
            _reservation = MemoryReservation.AcquireHost(probe, bytes, _cancel);
        }
        else if (_reservation is { } lease)
        {
            RetireTo(bytes);
            lease.RecheckHost(probe, _cancel);
        }
        _pending = bytes;
    }

    /// <summary>Retire completed work without requesting any new room, including before waiting for a reader.</summary>
    internal void RetireTo(long remaining)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(remaining);
        if (remaining >= _pending) return;
        long done = _pending - remaining;
        _reservation?.Materialized("host", done);
        _reservation?.Materialized("commit", done);
        _pending = remaining;
    }

    public void Dispose()
    {
        _reservation?.Dispose();
        _reservation = null;
        _publish = null;
        _pending = 0;
    }
}
