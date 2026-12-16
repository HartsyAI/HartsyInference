namespace HartsyInference.Engine.Audio;

/// <summary>Holds the parts a loader has built so far and frees them, newest first, when the load fails before <see cref="Commit"/>.
/// The runner a successful load returns disposes its own parts; the scope then lets go of them.</summary>
internal sealed class LoadScope : IDisposable
{
    private readonly List<IDisposable> _parts = [];

    /// <summary>A test seam: while set for the current async flow, called with each part right after the scope freed it.</summary>
    internal static readonly AsyncLocal<Action<IDisposable>?> Freed = new();

    /// <summary>Registers <paramref name="part"/> if it is disposable, and returns it.</summary>
    internal T Add<T>(T part)
    {
        if (part is IDisposable disposable)
        {
            _parts.Add(disposable);
        }
        return part;
    }

    /// <summary>The load succeeded: the runner owns every part now.</summary>
    internal void Commit() => _parts.Clear();

    /// <summary>Frees what was registered and not committed.</summary>
    public void Dispose()
    {
        for (int i = _parts.Count - 1; i >= 0; i--)
        {
            _parts[i].Dispose();
            Freed.Value?.Invoke(_parts[i]);
        }
        _parts.Clear();
    }
}
