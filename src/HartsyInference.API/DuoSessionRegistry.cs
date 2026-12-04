using HartsyInference.Engine.Features.DuoConversation;

namespace HartsyInference.API;

/// <summary>One open Duo conversation and the gate that keeps its calls one at a time: a session runs one call at a time, so a second call while
/// one runs is refused rather than queued behind a pull that can take minutes.</summary>
public sealed class DuoSessionEntry(DuoConversationSession session) : IDisposable
{
    private int _disposed;

    public DuoConversationSession Session { get; } = session;

    /// <summary>Held by the call in flight. It is never disposed, so a call that ends after the session closed releases it safely.</summary>
    public SemaphoreSlim Gate { get; } = new(1, 1);

    /// <summary>True while a call holds the session.</summary>
    public bool Busy => Gate.CurrentCount == 0;

    /// <summary>The index of the last chunk pulled, or -1: the end publishes that block.</summary>
    public int LastChunk { get; set; } = -1;

    /// <summary>Waits for a call in flight, then releases the session.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        Gate.Wait();
        try
        {
            Session.Dispose();
        }
        finally
        {
            Gate.Release();
        }
    }
}

/// <summary>Open Duo conversations by id (see <see cref="SessionRegistry{TSession}"/>), at most <c>maxSessions</c> at once. Closing one releases what
/// it holds on the devices; the idle sweep never closes one with a call in flight.</summary>
public sealed class DuoSessionRegistry(TimeSpan idleTimeout, int maxSessions)
    : SessionRegistry<DuoSessionEntry>(idleTimeout, static entry =>
    {
        entry.Dispose();
        return ValueTask.CompletedTask;
    })
{
    private int _opening;

    /// <summary>Most conversations open at once.</summary>
    public int MaxSessions { get; } = maxSessions;

    /// <summary>Reserves room for one more conversation; false when <see cref="MaxSessions"/> are open or opening. Pair with <see
    /// cref="EndOpen"/>.</summary>
    public bool TryBeginOpen()
    {
        int opening = Interlocked.Increment(ref _opening);
        if (Count + opening > MaxSessions)
        {
            Interlocked.Decrement(ref _opening);
            return false;
        }
        return true;
    }

    /// <summary>Ends a reservation, once the session is registered or the open failed.</summary>
    public void EndOpen() => Interlocked.Decrement(ref _opening);

    /// <inheritdoc/>
    protected override bool IsBusy(DuoSessionEntry session) => session.Busy;
}
