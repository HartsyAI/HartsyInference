namespace HartsyInference.Engine.Audio;

/// <summary>The lifetime both runner leases share: one pin on the runner's cache key, a call lock, and revocation when
/// the engine releases its audio models. Runner calls hold the lock, so a revocation or a Dispose waits for the call in
/// flight instead of letting the runner be disposed underneath it. A call of several steps, such as a long clip, stops at
/// its next step once the lease closes, so the wait stays short.</summary>
internal abstract class AudioRunnerLease : IDisposable
{
    private const string RevokedReason =
        "The engine released its audio models (Dispose, FreeMemory, or a backend or placement change); open a new lease.";

    private readonly AudioRuntime _runtime;
    private readonly IDisposable _pin;
    private readonly CancellationTokenSource _closing = new();
    private readonly object _callLock = new();
    private string? _closedReason;
    private int _pinReleased;

    /// <summary>Pins <paramref name="key"/> in <paramref name="cache"/> for the lease's lifetime.</summary>
    protected AudioRunnerLease(AudioRuntime runtime, IAudioRunnerCache cache, string key)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(cache);
        _runtime = runtime;
        _pin = cache.Pin(key);
        ModelKey = new AudioJob(cache, key).ModelKey;
    }

    /// <summary>The prefixed model key, e.g. <c>tts:hexgrad/Kokoro-82M</c>, for messages.</summary>
    internal string ModelKey { get; }

    /// <summary>Holds the call lock until runner access ends, including when the call fails.</summary>
    protected CallScope BeginCall()
    {
        Monitor.Enter(_callLock);
        return new CallScope(this);
    }

    /// <summary>Cancelled when the lease closes, so a call of several runner steps stops between them
    /// instead of running on against a released runner.</summary>
    protected CancellationToken Closing => _closing.Token;

    /// <summary>Closes the lease for an engine release, waiting up to <paramref name="wait"/> for a call in flight.
    /// Returns false when the wait ran out and the lease was closed with that call still running.</summary>
    internal bool Revoke(TimeSpan wait)
    {
        Signal(RevokedReason);
        return TryClose(wait);
    }

    /// <summary>Throws once the lease is disposed or revoked. Check inside the call scope.</summary>
    protected void ThrowIfClosed()
    {
        string? reason = Volatile.Read(ref _closedReason);
        if (reason is not null)
        {
            throw new ObjectDisposedException(GetType().Name, reason);
        }
    }

    /// <summary>Records why the lease closed and cancels <see cref="Closing"/>; the first reason wins.
    /// Takes no lock, so a Dispose can stop a long call before it waits for it.</summary>
    private void Signal(string reason)
    {
        if (Interlocked.CompareExchange(ref _closedReason, reason, null) is null)
        {
            _closing.Cancel();
        }
    }

    /// <summary>Runs once under the call lock after the final call and before releasing the pin.</summary>
    protected virtual void OnClosed()
    {
    }

    private bool TryClose(TimeSpan wait)
    {
        // A caller inside a runner callback can re-enter the monitor but is still using its weights.
        if (Monitor.IsEntered(_callLock) || !Monitor.TryEnter(_callLock, wait))
        {
            return false;
        }
        try
        {
            if (Interlocked.Exchange(ref _pinReleased, 1) == 0)
            {
                try
                {
                    OnClosed();
                }
                finally
                {
                    _pin.Dispose();
                    _runtime.Unregister(this);
                }
            }
            return true;
        }
        finally
        {
            Monitor.Exit(_callLock);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        string reason = $"The lease on '{ModelKey}' was disposed.";
        Signal(reason);
        TryClose(Timeout.InfiniteTimeSpan);
    }

    /// <summary>Completes a timed-out revocation at the first safe point, without a waiting worker.</summary>
    protected readonly struct CallScope(AudioRunnerLease owner) : IDisposable
    {
        public void Dispose()
        {
            Monitor.Exit(owner._callLock);
            // Check after exit so a zero-timeout revocation cannot miss the end of this call.
            if (Volatile.Read(ref owner._closedReason) is not null)
            {
                owner.TryClose(TimeSpan.Zero);
            }
        }
    }
}
