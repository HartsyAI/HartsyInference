using System.Runtime.CompilerServices;

namespace HartsyInference.Core.Backends;

/// <summary>
/// Turns <see cref="IBackend.HighPrecisionGemm"/> on for a model's forward pass and puts the previous setting back, even when the pass throws. For models whose
/// reference is plain F32 and whose output is a measured quantity (metric depth): on CUDA the F32 GEMMs and attention then skip TF32, which is about
/// 1e-3 off a plain-F32 lane, instead of the engine-wide TF32 default. Backends without TF32 ignore the switch.
/// <para>On CUDA the switch also makes a BF16 weight upcast to F32 on every call (no cached cast), so a BF16 or F16 model would not get half-precision GEMMs under
/// this scope; it is meant for models whose weights are F32.</para>
/// <para>Thread safety: scopes on one backend are counted under a lock. The first scope to open saves the backend's setting and turns exact GEMMs on;
/// the last scope to close puts the saved setting back, whatever order the scopes close in and on whichever thread. Disposing a scope (or a copy of it)
/// a second time does nothing. The switch is still one property of the backend, so while any scope is open, other work on that backend also gets
/// exact GEMMs: slower, not wrong. Code that writes <see cref="IBackend.HighPrecisionGemm"/> directly while a scope is open is not coordinated with it.</para>
/// </summary>
public readonly struct ExactGemmScope : IDisposable
{
    /// <summary>The open-scope count of each backend, keyed by reference; an entry goes away with its backend.</summary>
    private static readonly ConditionalWeakTable<IBackend, BackendState> States = new();

    private readonly Lease? _lease;

    /// <summary>Switches <paramref name="backend"/> to exact GEMMs until the scope is disposed.</summary>
    public ExactGemmScope(IBackend backend) : this(backend, exact: true)
    {
    }

    /// <summary>With <paramref name="exact"/> false the scope changes nothing: the backend keeps its own GEMM precision (TF32 by default on CUDA).</summary>
    public ExactGemmScope(IBackend backend, bool exact)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (!exact) return;
        BackendState state = States.GetValue(backend, static _ => new BackendState());
        // Allocated before counting, so nothing between the count and the assignment can fail and leak an open scope.
        Lease lease = new(backend, state);
        lock (state)
        {
            if (state.Open == 0) state.Original = backend.HighPrecisionGemm;
            // Re-asserted under an open scope too, in case a direct writer turned it off meanwhile.
            if (!backend.HighPrecisionGemm) backend.HighPrecisionGemm = true;
            // Counted only after the setter returned, so a setter that throws leaves no open scope behind.
            state.Open++;
        }
        _lease = lease;
    }

    /// <summary>Closes the scope. The last open scope on the backend restores the setting the backend had when the first one opened.</summary>
    public void Dispose() => _lease?.Release();

    /// <summary>How many scopes are open on a backend and the setting to restore when the last one closes. Guarded by its own monitor.</summary>
    private sealed class BackendState
    {
        public int Open;
        public bool Original;
    }

    /// <summary>One open scope. Shared by every copy of the struct, so a second dispose cannot close another scope's count.</summary>
    private sealed class Lease(IBackend backend, BackendState state)
    {
        private int _released;

        public void Release()
        {
            if (Interlocked.Exchange(ref _released, 1) != 0) return;
            lock (state)
            {
                if (--state.Open == 0) backend.HighPrecisionGemm = state.Original;
            }
        }
    }
}
