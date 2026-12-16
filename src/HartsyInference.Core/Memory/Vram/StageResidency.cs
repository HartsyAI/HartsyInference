using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Memory.Vram;

/// <summary>What a caller asks of <see cref="StageResidency.Plan"/>.</summary>
public enum StageResidencyRequest
{
    /// <summary>Measure free VRAM: keep every stage resident when it all fits, else run one stage at a time.</summary>
    Auto = 0,

    /// <summary>One stage's weights at a time, even where everything would fit.</summary>
    Sequential = 1,

    /// <summary>Every stage resident; the free memory is not read, and a run that does not fit fails.</summary>
    Resident = 2,

    /// <summary>The caller's own behaviour, untouched: no backend call is made for residency at all.</summary>
    Unmanaged = 3,
}

/// <summary>Where one run's stage weights live, as decided by <see cref="StageResidency.Plan"/>.</summary>
public enum StagePlacement
{
    /// <summary>No residency call is made, before, during or after the run, even when it fails.</summary>
    Unmanaged = 0,

    /// <summary>Every stage stays on the device after its first use.</summary>
    Resident = 1,

    /// <summary>A stage's weights are uploaded for that stage and freed when it ends, so two stages are never held together.</summary>
    Sequential = 2,
}

/// <summary>Stage-by-stage weight residency for a pipeline whose stages (text encoder, transformer, VAE, ...) are separate weight sets: decides once per
/// run whether everything fits, runs a stage with its weights and releases them afterwards, frees on a failure, and drops what it knows when the backend
/// changes or the device was swept behind its back.</summary>
/// <remarks><para>One instance belongs to one pipeline, because it remembers what that pipeline left on the device. It is not thread-safe: a pipeline runs one
/// request at a time.</para>
/// <para>The stage list is a delegate, not a snapshot: a pipeline that reloads its weights replaces its tensor objects, and the device cache is keyed by them.</para>
/// <para>A backend that cannot report its memory (total of zero, the CPU backend) is treated as "does not fit", so <see cref="StageResidencyRequest.Auto"/>
/// runs sequentially there. On the CPU backend that costs nothing: its preload and free are no-ops.</para></remarks>
public sealed class StageResidency
{
    private readonly Func<IEnumerable<IEnumerable<Tensor>>> _stages;
    private readonly bool _preloadResident;

    /// <summary>Bytes believed to be held resident, added back into the live free-memory reading so the pipeline's own allocation is not mistaken for outside pressure.</summary>
    private long _residentBytes;

    /// <summary>The backend <see cref="_residentBytes"/> was measured against.</summary>
    private IBackend? _residentBackend;

    /// <summary>The backend the last unmanaged run used. That run may have left weights there which <see cref="_residentBytes"/> does not count, so the next managed
    /// plan frees every stage on it once.</summary>
    private IBackend? _unmanagedBackend;

    /// <summary>Set once a resident run genuinely ran out of VRAM; <see cref="StageResidencyRequest.Auto"/> then never chooses resident again.</summary>
    private bool _residentDisabledByOom;

    /// <param name="stages">Every stage's weights, read at each use. Freeing them all must be safe at any time.</param>
    /// <param name="preloadResident">True when a resident stage still preloads its weights (uploads them up front); false when the resident path only leaves
    /// weights to be uploaded by their first use, which is what a pipeline that never preloaded does today.</param>
    public StageResidency(Func<IEnumerable<IEnumerable<Tensor>>> stages, bool preloadResident)
    {
        ArgumentNullException.ThrowIfNull(stages);
        _stages = stages;
        _preloadResident = preloadResident;
    }

    /// <summary>The request a <see cref="LowVramMode"/> means: auto measures, on is sequential, off leaves the caller's behaviour alone.</summary>
    public static StageResidencyRequest RequestFor(LowVramMode mode) => mode switch
    {
        LowVramMode.ForceOn => StageResidencyRequest.Sequential,
        LowVramMode.ForceOff => StageResidencyRequest.Unmanaged,
        _ => StageResidencyRequest.Auto,
    };

    /// <summary>Bytes believed resident, for diagnostics and tests.</summary>
    public long ResidentBytes => _residentBytes;

    /// <summary>Decides where this run's stages live. Call once per run, before its first stage.</summary>
    /// <param name="weightBytes">Device bytes of every stage this run touches, resident together.</param>
    /// <param name="workingBytes">Extra device bytes the run needs beside the weights at its peak (caches, buffers, a tile). It counts toward fitting
    /// but is never added back as resident, because it is gone when the run ends.</param>
    public StagePlacement Plan(IBackend backend, StageResidencyRequest request, long weightBytes, long workingBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (request == StageResidencyRequest.Unmanaged)
        {
            _unmanagedBackend = backend;
            return StagePlacement.Unmanaged;
        }
        FreeUnmanaged();
        switch (request)
        {
            case StageResidencyRequest.Resident:
                // The free memory is not read, but the bytes are recorded because the run will not free them.
                ReconcileBackend(backend);
                _residentBytes = Math.Max(_residentBytes, weightBytes);
                return StagePlacement.Resident;
            case StageResidencyRequest.Sequential:
                ReconcileBackend(backend);
                DropResident(backend);
                return StagePlacement.Sequential;
            default:
                return FitsResident(backend, weightBytes, workingBytes) ? StagePlacement.Resident : StagePlacement.Sequential;
        }
    }

    /// <summary>Runs one stage. Sequential uploads <paramref name="weights"/> first and frees them afterwards, whether the stage returns, throws or is cancelled;
    /// resident preloads them when this instance was built to and never frees; unmanaged just runs the stage.</summary>
    public T Run<T>(IBackend backend, StagePlacement placement, IEnumerable<Tensor> weights, Func<T> stage)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(stage);
        if (placement == StagePlacement.Unmanaged || (placement == StagePlacement.Resident && !_preloadResident))
        {
            return stage();
        }
        List<Tensor> held = [.. weights];
        backend.PreloadWeights(held);
        try
        {
            return stage();
        }
        finally
        {
            if (placement == StagePlacement.Sequential)
            {
                // Weights are driver allocations, the caches and buffers a stage used sit in the pool: handing the pool back keeps this stage's peak
                // from adding to the next stage's weights.
                backend.FreeWeights(held);
                backend.TrimMemoryPool();
            }
        }
    }

    /// <inheritdoc cref="Run{T}"/>
    public void Run(IBackend backend, StagePlacement placement, IEnumerable<Tensor> weights, Action stage)
    {
        ArgumentNullException.ThrowIfNull(stage);
        Run<object?>(backend, placement, weights, () =>
        {
            stage();
            return null;
        });
    }

    /// <summary>Cleans up after a failed or cancelled run: device state is unknown, so every stage is freed and the count zeroed. Only a failed resident run that
    /// ran out of VRAM indicts the resident decision; a sequential run failing says nothing about it. An unmanaged run is left alone.</summary>
    public void Fail(IBackend backend, StagePlacement placement, Exception error)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(error);
        if (placement == StagePlacement.Unmanaged) return;
        _residentBytes = 0;
        FreeAll(backend);
        if (placement == StagePlacement.Resident && IsOutOfVram(error)) _residentDisabledByOom = true;
    }

    /// <summary>Frees what a resident run left on the device and forgets it. For a reload (the old tensors are about to be replaced) and for disposal.
    /// What an unmanaged run left stays the caller's: the device copies go with their tensors.</summary>
    public void Release()
    {
        if (_residentBackend is not null && _residentBytes > 0) FreeAll(_residentBackend);
        _residentBytes = 0;
    }

    /// <summary>True if <paramref name="error"/> or anything in its exception tree, including every <see cref="AggregateException"/> branch, is an <see cref="OutOfVramException"/>.</summary>
    public static bool IsOutOfVram(Exception? error, int depth = 0)
    {
        if (error is null || depth > 8) return false;
        if (error is OutOfVramException) return true;
        if (error is AggregateException aggregate)
        {
            foreach (Exception inner in aggregate.InnerExceptions)
            {
                if (IsOutOfVram(inner, depth + 1)) return true;
            }
            return false;
        }
        return IsOutOfVram(error.InnerException, depth + 1);
    }

    /// <summary>True when <paramref name="freeBytes"/> covers <paramref name="requiredBytes"/> plus a third again for activations, plus <paramref name="workingBytes"/>.
    /// <paramref name="totalBytes"/> not being positive means the backend can't report VRAM at all (the CPU backend, mainly), which this treats as
    /// "assume the worst" rather than as boundless free memory.</summary>
    public static bool ResidentWithinBudget(long freeBytes, long totalBytes, long requiredBytes, long workingBytes = 0) =>
        totalBytes > 0 && freeBytes >= requiredBytes + requiredBytes / 3 + workingBytes;

    /// <summary>True when device usage is below what the pipeline alone believes it holds resident, meaning an external sweep freed at least that much.</summary>
    public static bool WasSweptExternally(long usedBytes, long residentBytes) => usedBytes < residentBytes;

    /// <summary>Total device bytes <paramref name="weights"/> would occupy, element count times dtype size.</summary>
    public static long WeightBytes(IEnumerable<Tensor> weights)
    {
        long total = 0;
        foreach (Tensor w in weights) total += Tensor.ComputeByteSize(w.Shape, w.DType);
        return total;
    }

    /// <summary>True when free VRAM, plus this pipeline's own resident bytes, covers the stages and the working set.</summary>
    private bool FitsResident(IBackend backend, long weightBytes, long workingBytes)
    {
        if (_residentDisabledByOom) return false;
        ReconcileBackend(backend);
        // The pool keeps the last run's caches reserved, which the driver's free figure counts as used. Handing it back first is what
        // lets a second run on a card that holds everything still see that it fits.
        backend.TrimMemoryPool();
        (long freeBytes, long totalBytes) = backend.GetVramInfo();
        if (WasSweptExternally(totalBytes - freeBytes, _residentBytes))
        {
            _residentBytes = 0;
        }
        bool fits = ResidentWithinBudget(freeBytes + _residentBytes, totalBytes, weightBytes, workingBytes);
        if (!fits) DropResident(backend);
        // A run that touches part of the stages must not shrink what the others still hold: the larger figure stays. A sweep, a drop and a new backend
        // have already zeroed the old one.
        _residentBytes = fits ? Math.Max(_residentBytes, weightBytes) : 0;
        return fits;
    }

    /// <summary>Frees every stage, so one this run does not itself touch can't stay stranded resident, and zeroes the count.</summary>
    private void DropResident(IBackend backend)
    {
        if (_residentBytes > 0) FreeAll(backend);
        _residentBytes = 0;
    }

    /// <summary>Frees every stage on the backend an unmanaged run used, before a managed one counts on the memory.</summary>
    private void FreeUnmanaged()
    {
        if (_unmanagedBackend is null) return;
        FreeAll(_unmanagedBackend);
        if (ReferenceEquals(_unmanagedBackend, _residentBackend)) _residentBytes = 0;
        _unmanagedBackend = null;
    }

    private void FreeAll(IBackend backend)
    {
        foreach (IEnumerable<Tensor> stage in _stages()) backend.FreeWeights(stage);
    }

    /// <summary>Resets residency tracking to a cold start, freeing the prior backend's weights, when <paramref name="backend"/> differs from last time.</summary>
    private void ReconcileBackend(IBackend backend)
    {
        if (ReferenceEquals(backend, _residentBackend)) return;
        if (_residentBackend is not null && _residentBytes > 0)
        {
            FreeAll(_residentBackend);
        }
        _residentBytes = 0;
        _residentBackend = backend;
    }
}
