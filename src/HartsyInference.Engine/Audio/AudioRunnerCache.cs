using System.Collections.Concurrent;
using HartsyInference.Core.Logging;

namespace HartsyInference.Engine.Audio;

/// <summary>Caches loaded audio runners by resolved model key so a repeated request reuses the resident pipeline. One instance per category per <see cref="AudioRuntime"/> (i.e. per engine), which owns it and sweeps it on memory pressure — runners bind device state, so caches must never be shared across engines/devices. A <see cref="Pin"/> exempts a key from that sweep for callers that must keep a model warm across other jobs (a voice session alternating STT and TTS, an "always resident" setting); the engine's own release path ignores pins because a runner bound to a device that is going away cannot stay.</summary>
internal sealed class AudioRunnerCache<TRunner>(string category) : IAudioRunnerCache
    where TRunner : class, IDisposable
{
    private readonly ConcurrentDictionary<string, TRunner> _entries = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, int> _pins = new(StringComparer.Ordinal);
    private readonly object _loadLock = new();
    private int _retiring;

    /// <inheritdoc/>
    public string Category { get; } = category;

    /// <summary>Returns the cached runner for <paramref name="key"/>, loading it when absent. The double-check keeps two concurrent callers from keeping two copies of the same model resident.</summary>
    internal async Task<TRunner> GetOrLoadAsync(string key, Func<CancellationToken, Task<TRunner>> load, CancellationToken cancel)
    {
        if (_entries.TryGetValue(key, out TRunner? existing))
        {
            return existing;
        }
        TRunner loaded = await load(cancel).ConfigureAwait(false);
        lock (_loadLock)
        {
            if (_entries.TryGetValue(key, out TRunner? raced))
            {
                loaded.Dispose();
                return raced;
            }
            _entries[key] = loaded;
            return loaded;
        }
    }

    /// <inheritdoc/>
    public bool IsResident(string key) => _entries.ContainsKey(key);

    /// <summary>Read a loaded runner under the audio runtime's generation lock.</summary>
    internal TRunner? Resident(string key) => _entries.GetValueOrDefault(key);

    /// <summary>Keys of every resident runner, in no particular order. Diagnostics and test seam.</summary>
    internal IReadOnlyCollection<string> ResidentKeys => [.. _entries.Keys];

    /// <inheritdoc/>
    public IDisposable Pin(string key)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(key);
        _pins.AddOrUpdate(key, 1, static (_, holds) => holds + 1);
        return new PinHandle(this, key);
    }

    /// <inheritdoc/>
    public bool IsPinned(string key) => _pins.TryGetValue(key, out int holds) && holds > 0;

    /// <inheritdoc/>
    public IReadOnlyList<string> UnloadAllExcept(string? keepKey, bool includePinned = false)
    {
        List<string>? dropped = null;
        foreach (string key in _entries.Keys)
        {
            if (string.Equals(key, keepKey, StringComparison.Ordinal))
            {
                continue;
            }
            if (!includePinned && IsPinned(key))
            {
                Logs.Debug($"[Audio] Keeping pinned {Category} model '{key}' resident through eviction.");
                continue;
            }
            if (!Drop(key))
            {
                continue;
            }
            (dropped ??= []).Add(key);
        }
        return dropped ?? [];
    }

    /// <summary>Drops the runner for <paramref name="key"/> unless a <see cref="Pin"/> holds it, and reports whether one was dropped. For a caller that
    /// must have a model gone before the next one loads; the sweep of <see cref="UnloadAllExcept"/> is for memory pressure.</summary>
    /// <param name="beforeDispose">Runs on the runner just removed, before it is disposed, so its device copies can be freed while it can still name them.</param>
    internal bool Unload(string key, Action<TRunner>? beforeDispose = null)
    {
        if (IsPinned(key))
        {
            Logs.Debug($"[Audio] Keeping pinned {Category} model '{key}' resident.");
            return false;
        }
        return Drop(key, beforeDispose);
    }

    /// <inheritdoc/>
    bool IAudioRunnerCache.UnloadIfUnpinned(string key) => Unload(key);

    /// <inheritdoc/>
    public bool IsEmpty => _entries.IsEmpty && Volatile.Read(ref _retiring) == 0;

    /// <inheritdoc/>
    void IAudioRunnerCache.DetachAll(Action<string, Action> retire)
    {
        foreach (string key in _entries.Keys)
        {
            Interlocked.Increment(ref _retiring);
            if (!_entries.TryRemove(key, out TRunner? runner))
            {
                Interlocked.Decrement(ref _retiring);
                continue;
            }
            // Detached runners can still own device allocations. Keep device-wide sweeps disabled until disposal.
            retire(new AudioJob(this, key).ModelKey, () =>
            {
                try
                {
                    DisposeRunner(key, runner, null);
                }
                finally
                {
                    Interlocked.Decrement(ref _retiring);
                }
            });
        }
    }

    /// <summary>Removes the entry and disposes its runner; false when there was none.</summary>
    private bool Drop(string key, Action<TRunner>? beforeDispose = null)
    {
        if (!_entries.TryRemove(key, out TRunner? runner))
        {
            return false;
        }
        DisposeRunner(key, runner, beforeDispose);
        return true;
    }

    private void DisposeRunner(string key, TRunner runner, Action<TRunner>? beforeDispose)
    {
        try
        {
            // A failing hook must not keep the runner's own memory: it is disposed in every case, and the failure is logged.
            try
            {
                beforeDispose?.Invoke(runner);
            }
            finally
            {
                runner.Dispose();
            }
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Audio] Unloading resident model '{key}' failed: {ex.Message}");
        }
    }

    /// <summary>Releases one hold on <paramref name="key"/>, removing the entry at zero so <see cref="IsPinned"/> stays a plain lookup.</summary>
    private void Unpin(string key)
    {
        while (_pins.TryGetValue(key, out int holds))
        {
            if (holds <= 1)
            {
                if (_pins.TryRemove(new KeyValuePair<string, int>(key, holds)))
                {
                    return;
                }
            }
            else if (_pins.TryUpdate(key, holds - 1, holds))
            {
                return;
            }
        }
    }

    /// <summary>One hold on one key; disposing twice releases once.</summary>
    private sealed class PinHandle(AudioRunnerCache<TRunner> owner, string key) : IDisposable
    {
        private int _released;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _released, 1) == 0)
            {
                owner.Unpin(key);
            }
        }
    }
}
