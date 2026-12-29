namespace HartsyInference.Engine.Services;

/// <summary>A lease that can be given back before the generation block ends. Repeated releases are safe.</summary>
internal sealed class ReleasableLease(IDisposable inner) : IDisposable
{
    private int _released;

    public void Release()
    {
        if (Interlocked.Exchange(ref _released, 1) == 0)
            inner.Dispose();
    }

    public void Dispose() => Release();
}
