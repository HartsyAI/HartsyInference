using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Placement;

/// <summary>Sets up expert offload for a loaded mixture-of-experts model, the same way for every service that offers it: the
/// dense weights are preloaded, a device expert cache of the planned budget holds the routed experts it can, seeded evenly across
/// the layers, and the rest run on the CPU.</summary>
public static class ExpertOffloadSetup
{
    /// <summary>Attaches an expert offload of <paramref name="budgetBytes"/> to <paramref name="model"/> on <paramref name="backend"/>.
    /// Dequantized weight casts stop being cached on the backend first: a prefill's casts would otherwise grow into the memory the
    /// plan gave the expert cache. The caller owns the returned offload and disposes it with the model.</summary>
    /// <param name="backend">The device the model runs on; must be CUDA.</param>
    /// <param name="model">The loaded model.</param>
    /// <param name="denseGroups">Every weight except the routed experts, grouped for <see cref="IBackend.PreloadWeightGroups"/>.</param>
    /// <param name="budgetBytes">Device bytes the expert cache may hold.</param>
    /// <param name="logTag">Prefix for the log line that reports the cache.</param>
    /// <exception cref="HartsyInferenceException">The backend is not CUDA.</exception>
    public static MoeExpertOffload Attach(IBackend backend, IExpertOffloadTarget model, IEnumerable<IReadOnlyList<Tensor>> denseGroups,
        long budgetBytes, string logTag) =>
        AttachPlanned(backend, model, denseGroups, budgetBytes, logTag, null, CancellationToken.None);

    internal static MoeExpertOffload AttachPlanned(IBackend backend, IExpertOffloadTarget model, IEnumerable<IReadOnlyList<Tensor>> denseGroups,
        long budgetBytes, string logTag, TextPlacement? plan, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(denseGroups);
        if (backend is not CudaBackend)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        PreloadDense(backend, denseGroups, cancel);
        return AttachCore(backend, model, model.EnumerateExpertWeights(), budgetBytes, logTag, model.AttachExpertOffload,
            plan?.AdmissionPolicy, plan?.ExpertHostBudgetBytes, cancel);
    }

    /// <summary>Keep the entire preload in one backend rollback scope, checking cancellation between complete groups.</summary>
    internal static void PreloadDense(IBackend backend, IEnumerable<IReadOnlyList<Tensor>> groups, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        backend.CacheWeightCasts = false;
        backend.PreloadWeightGroups(cancel.CanBeCanceled ? CancellableGroups() : groups);
        cancel.ThrowIfCancellationRequested();

        IEnumerable<IReadOnlyList<Tensor>> CancellableGroups()
        {
            foreach (IReadOnlyList<Tensor> group in groups)
            {
                cancel.ThrowIfCancellationRequested();
                yield return group;
            }
            cancel.ThrowIfCancellationRequested();
        }
    }

    /// <summary>Only host-runnable misses support speculative admission. Device-only caches upload on demand.</summary>
    internal static TextPlacement CheckPrefetch(TextPlacement plan, MemoryPolicy? policy, bool autoCandidate = false)
    {
        if (policy?.Prefetch != "on" || !plan.Feasible) return plan;
        // One byte is the Qwen4 host-only sentinel. Generic layer splits do not attach a cache.
        if (plan is { CpuExperts: true, ExpertBudgetBytes: > 1, CanPrefetchExperts: not false }
            && (plan.Mode == TextPlacementMode.Offload || plan is { Mode: TextPlacementMode.Split, Qwen4Stages: not null }))
            return plan;
        string reason = plan.CanPrefetchExperts == false
            ? "No Qwen4 expert cache can hold a complete expert from its own layers. Increase the cache or use prefetch auto or off."
            : PrefetchRequirement;
        if (!autoCandidate) throw new NotSupportedException(reason);
        return plan with { Feasible = false, PrefetchRejected = true, Reason = reason };
    }

    internal const string PrefetchRequirement =
        "Text prefetch requires a CUDA GGUF expert cache with CPU-runnable misses. Use prefetch auto or off for this placement.";

    /// <summary>Called under the slot lock, before seeding and again for each admitted warm request.</summary>
    internal static void ApplyPrefetch(MoeExpertOffload offload, MemoryPolicy? policy) =>
        offload.PrefetchEnabled = policy?.Prefetch != "off";

    /// <summary>As <see cref="Attach"/>, for one stage of a layer-split model: only the MoE layers in
    /// <c>[startLayer, endLayer)</c> are routed through the offload and only their expert weights seed the cache. Dense
    /// weight groups must be this stage's, not the whole model's.</summary>
    /// <exception cref="HartsyInferenceException">The backend is not CUDA.</exception>
    public static MoeExpertOffload AttachStage(IBackend backend, IExpertOffloadTarget model, IEnumerable<IReadOnlyList<Tensor>> denseGroups,
        long budgetBytes, int startLayer, int endLayer, string logTag) =>
        AttachPlannedStage(backend, model, denseGroups, budgetBytes, startLayer, endLayer, logTag, null, CancellationToken.None);

    internal static MoeExpertOffload AttachPlannedStage(IBackend backend, IExpertOffloadTarget model, IEnumerable<IReadOnlyList<Tensor>> denseGroups,
        long budgetBytes, int startLayer, int endLayer, string logTag, MemoryPolicy? policy, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(denseGroups);
        if (backend is not CudaBackend)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        PreloadDense(backend, denseGroups, cancel);
        return AttachCore(backend, model, model.EnumerateStageExpertWeights(startLayer, endLayer), budgetBytes, logTag,
            offload => model.AttachStageExpertOffload(offload, startLayer, endLayer), policy, null, cancel);
    }

    private static MoeExpertOffload AttachCore(IBackend backend, IExpertOffloadTarget model, IEnumerable<Tensor> experts,
        long budgetBytes, string logTag, Func<MoeExpertOffload, IReadOnlyList<(int Layer, int ExpertCount)>> attach,
        MemoryPolicy? policy, long? hostCopyLimit, CancellationToken cancel)
    {
        if (backend is not CudaBackend cuda)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        // Materialize once: Create, the byte sum and a re-run-safe attach all read the same tensors.
        List<Tensor> expertList = [.. experts];
        cancel.ThrowIfCancellationRequested();
        MoeExpertOffload offload = CudaMoeOffload.Create(cuda, budgetBytes, model.ExpertHiddenSize, model.ExpertIntermediateSize, expertList);
        try
        {
            cancel.ThrowIfCancellationRequested();
            IReadOnlyList<(int Layer, int ExpertCount)> layers = attach(offload);
            int numExperts = layers.Count == 0 ? 0 : layers.Max(static l => l.ExpertCount);
            long expertBytes = expertList.Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
            int totalExperts = layers.Sum(static l => l.ExpertCount);
            long perExpert = Math.Max(1, expertBytes / Math.Max(1, totalExperts));
            int perLayer = (int)Math.Min(numExperts, budgetBytes / perExpert / Math.Max(1, layers.Count));
            ApplyPrefetch(offload, policy);
            offload.Seed(layers, perLayer, cancel);
            CudaExpertCache cache = (CudaExpertCache)offload.CacheBase;
            if (hostCopyLimit is long limit) cache.LimitHostCopies(limit);
            long hostCopies = CudaMoeOffload.EnableMissHostCopies(offload, expertBytes);
            // A fixed process knob sets the cap directly. The request can only narrow it.
            if (hostCopyLimit is long cap && hostCopies > cap)
            {
                cache.HostCopyCapBytes = cap;
                hostCopies = cap;
            }
            cancel.ThrowIfCancellationRequested();
            Logs.Info($"{logTag} Expert offload: {ByteFormat.GbF1(budgetBytes)} cache, seeded {cache.Stats.ResidentExperts} of {totalExperts} experts "
                + $"across {layers.Count} layers."
                + (hostCopies > 0 ? $" Device uploads can reuse up to {MemoryReservation.Size(hostCopies)} of host copies."
                    : " No separate host copies for device uploads."));
            return offload;
        }
        catch
        {
            try { offload.Dispose(); }
            catch (Exception cleanup) { Logs.Debug($"{logTag} Disposing failed expert load: {cleanup.Message}"); }
            throw;
        }
    }

    /// <summary>Attaches an expert offload with no CPU runner: a device cache of <paramref name="budgetBytes"/> holds the routed experts
    /// admission keeps, and every miss runs on the device from a copy uploaded for that call. For a model whose experts the packed CPU
    /// kernels cannot run (block-FP8 weights, a SiTU activation). The caller preloads the dense weights first; the cache starts empty
    /// and fills from what is actually routed, and weight casts stay cached. Attach before the first forward. The caller owns the
    /// returned offload and disposes it before the model.</summary>
    /// <exception cref="HartsyInferenceException">The backend is not CUDA.</exception>
    public static MoeExpertOffload AttachDeviceOnly(IBackend backend, IExpertOffloadTarget model, long budgetBytes, string logTag)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        if (backend is not CudaBackend cuda)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        MoeExpertOffload offload = CudaMoeOffload.CreateDeviceOnly(cuda, budgetBytes, model.EnumerateExpertWeights());
        try
        {
            IReadOnlyList<(int Layer, int ExpertCount)> layers = model.AttachExpertOffload(offload);
            Logs.Info($"{logTag} Expert cache: {ByteFormat.GbF1(budgetBytes)} on the device across {layers.Count} MoE layers; misses run on the "
                + "device from a per-call upload.");
            return offload;
        }
        catch
        {
            offload.Dispose();
            throw;
        }
    }
}
