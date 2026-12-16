using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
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
        long budgetBytes, string logTag)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(denseGroups);
        if (backend is not CudaBackend)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        backend.CacheWeightCasts = false;
        backend.PreloadWeightGroups(denseGroups);
        return AttachCore(backend, model, model.EnumerateExpertWeights(), budgetBytes, logTag, model.AttachExpertOffload);
    }

    /// <summary>As <see cref="Attach"/>, for one stage of a layer-split model: only the MoE layers in
    /// <c>[startLayer, endLayer)</c> are routed through the offload and only their expert weights seed the cache. Dense
    /// weight groups must be this stage's, not the whole model's.</summary>
    /// <exception cref="HartsyInferenceException">The backend is not CUDA.</exception>
    public static MoeExpertOffload AttachStage(IBackend backend, IExpertOffloadTarget model, IEnumerable<IReadOnlyList<Tensor>> denseGroups,
        long budgetBytes, int startLayer, int endLayer, string logTag)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(denseGroups);
        if (backend is not CudaBackend)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        backend.CacheWeightCasts = false;
        backend.PreloadWeightGroups(denseGroups);
        return AttachCore(backend, model, model.EnumerateStageExpertWeights(startLayer, endLayer), budgetBytes, logTag,
            offload => model.AttachStageExpertOffload(offload, startLayer, endLayer));
    }

    private static MoeExpertOffload AttachCore(IBackend backend, IExpertOffloadTarget model, IEnumerable<Tensor> experts,
        long budgetBytes, string logTag, Func<MoeExpertOffload, IReadOnlyList<(int Layer, int ExpertCount)>> attach)
    {
        if (backend is not CudaBackend cuda)
        {
            throw new HartsyInferenceException($"Expert offload needs a CUDA backend; this model runs on {backend.Capabilities.Name}.");
        }
        // Materialize once: Create, the byte sum and a re-run-safe attach all read the same tensors.
        List<Tensor> expertList = [.. experts];
        MoeExpertOffload offload = CudaMoeOffload.Create(cuda, budgetBytes, model.ExpertHiddenSize, model.ExpertIntermediateSize, expertList);
        try
        {
            IReadOnlyList<(int Layer, int ExpertCount)> layers = attach(offload);
            int numExperts = layers.Count == 0 ? 0 : layers.Max(static l => l.ExpertCount);
            long expertBytes = expertList.Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
            int totalExperts = layers.Sum(static l => l.ExpertCount);
            long perExpert = Math.Max(1, expertBytes / Math.Max(1, totalExperts));
            int perLayer = (int)Math.Min(numExperts, budgetBytes / perExpert / Math.Max(1, layers.Count));
            offload.Seed(layers, perLayer);
            long hostCopies = CudaMoeOffload.EnableMissHostCopies(offload, expertBytes);
            Logs.Info($"{logTag} Expert offload: {ByteFormat.GbF1(budgetBytes)} cache, seeded {perLayer} of {numExperts} experts in "
                + $"each of {layers.Count} layers; misses upload from up to {ByteFormat.GbF1(hostCopies)} of page-locked host copies"
                + (hostCopies > 0 ? "." : " (none: every miss reads the mapped file)."));
            return offload;
        }
        catch
        {
            offload.Dispose();
            throw;
        }
    }

    /// <summary>Attaches an expert offload with no CPU runner: a device cache of <paramref name="budgetBytes"/> holds the routed experts
    /// admission keeps, and every miss runs on the device from a copy uploaded for that call. For a model whose experts the packed CPU
    /// kernels cannot run (block-FP8 weights, a SiTU activation). The caller preloads the dense weights first; the cache starts empty
    /// and fills from what is actually routed, and weight casts stay cached. Attach before the first forward. The caller owns the
    /// returned offload and disposes it before the model.</summary>
    /// <param name="missHostCopies">Gives the misses page-locked host copies of the experts the cache cannot hold (<see cref="CudaMoeOffload.EnableMissHostCopies"/>,
    /// sized by <see cref="EngineKnobs.MoeExpertHostCopyMb"/>): each expert is read from its file once, and every later upload is one asynchronous copy.
    /// Off by default: without it each miss is read from the file and copied in chunks the host waits for.</param>
    /// <exception cref="HartsyInferenceException">The backend is not CUDA.</exception>
    public static MoeExpertOffload AttachDeviceOnly(IBackend backend, IExpertOffloadTarget model, long budgetBytes, string logTag,
        bool missHostCopies = false)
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
            string copies = " from a per-call upload that reads the file.";
            if (missHostCopies)
            {
                long expertBytes = model.EnumerateExpertWeights().Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
                long cap = CudaMoeOffload.EnableMissHostCopies(offload, expertBytes);
                long beyond = Math.Max(0, expertBytes - budgetBytes);
                copies = cap > 0
                    ? $" from page-locked host copies (up to {ByteFormat.GbF1(cap)}, which covers {(beyond == 0 ? 100 : Math.Min(100, cap * 100 / beyond))} % of the "
                      + $"{ByteFormat.GbF1(beyond)} of experts the cache cannot hold; the rest read the file)."
                    : " from a per-call upload that reads the file (no host copies: the cap is 0).";
            }
            Logs.Info($"{logTag} Expert cache: {ByteFormat.GbF1(budgetBytes)} on the device across {layers.Count} MoE layers; misses run on the "
                + "device" + copies);
            return offload;
        }
        catch
        {
            offload.Dispose();
            throw;
        }
    }
}
