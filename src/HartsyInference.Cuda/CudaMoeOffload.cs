using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

/// <summary>Builds a <see cref="MoeExpertOffload"/> on a CUDA backend: a <see cref="CudaExpertCache"/> for the resident experts and the
/// packed CPU kernels for the rest.</summary>
public static class CudaMoeOffload
{
    /// <summary>Decay of an expert's recent-use score per routed access. With 8 experts per token over 48 layers a step is
    /// 1/384 of a token, so a score halves over about 50 tokens: recent enough to follow a prompt, long enough not to chase noise.</summary>
    public const double ScoreDecayPerAccess = 0.99996;

    /// <summary>How much colder than the current victim a candidate must be to replace it, so eviction does not flip between
    /// near-equal experts.</summary>
    public const double VictimHysteresis = 0.25;

    /// <summary>Creates the offload. Every expert tensor is kept out of the backend's auto-promotion: an expert's residency belongs to
    /// the cache, and a promoted copy would outlive the eviction meant to free it, or a streamed copy would stay behind.</summary>
    /// <param name="backend">The device the cache lives on.</param>
    /// <param name="budgetBytes">Device bytes the cache may hold.</param>
    /// <param name="hidden">Model width H.</param>
    /// <param name="intermediate">Expert inner width I.</param>
    /// <param name="expertTensors">Every routed expert projection of the model.</param>
    public static MoeExpertOffload Create(CudaBackend backend, long budgetBytes, int hidden, int intermediate, IEnumerable<Tensor> expertTensors)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(expertTensors);
        CudaExpertCache cache = new(backend, budgetBytes);
        try
        {
            if (backend.StreamingCache is CudaStreamingWeightCache streaming)
                streaming.ExcludeFromAutoPromotion(expertTensors);
            MoeExpertOffload? offload = null;
            // The runner reads each projection in its tensor's own format (Q4_K_M mixes Q4_K and Q6_K) through the offload's registry.
            PackedExpertHostRunner runner = new(hidden, intermediate, key => offload!.Resolve(key));
            offload = CreateOffload(cache, runner);
            return offload;
        }
        catch
        {
            cache.Dispose();
            throw;
        }
    }

    /// <summary>The offload over <paramref name="cache"/> with the admission and eviction rule <see cref="EngineKnobs.MoeAdmitAfterMisses"/>
    /// selects: the decayed-frequency score by default, or admission after K misses with least-recently-used eviction.</summary>
    private static MoeExpertOffload CreateOffload(CudaExpertCache cache, IExpertHostRunner? host)
    {
        int admitAfter = EngineKnobs.MoeAdmitAfterMisses.Value;
        if (admitAfter <= 0) return new MoeExpertOffload(cache, host, new DecayedLfuHysteresisPolicy(ScoreDecayPerAccess, VictimHysteresis));
        return new MoeExpertOffload(cache, host, new LruResidencyPolicy()) { AdmitAfterMisses = admitAfter };
    }

    /// <summary>Host RAM left to the system when <see cref="EngineKnobs.MoeExpertHostCopyMb"/> sizes the expert host copies itself.</summary>
    public const long HostCopyReserveBytes = 8L << 30;

    /// <summary>Gives the offload's misses page-locked host copies (<see cref="EngineKnobs.MoeExpertHostCopyMb"/>): a missed expert is read from
    /// its mapping once into page-locked memory and every later upload of it is one asynchronous copy. Call after the cache is seeded, so the
    /// seed uploads do not take copies. Automatic sizing takes the expert bytes the cache cannot hold, up to the available RAM less
    /// <see cref="HostCopyReserveBytes"/>; experts past the cap keep reading the file.</summary>
    /// <returns>The cap set, in bytes.</returns>
    public static long EnableMissHostCopies(MoeExpertOffload offload, long expertBytes)
    {
        ArgumentNullException.ThrowIfNull(offload);
        if (offload.CacheBase is not CudaExpertCache cache) return 0;
        long knob = EngineKnobs.MoeExpertHostCopyMb.Value;
        if (knob >= 0)
        {
            cache.AutoHostCopyExpertBytes = 0;
            cache.HostCopyCapBytes = knob << 20;
            return cache.HostCopyCapBytes;
        }
        cache.AutoHostCopyExpertBytes = expertBytes;
        return RefreshMissHostCopies(offload);
    }

    /// <summary>The automatic miss host-copy cap: the expert bytes the budget does not hold, with one sixteenth more, and never more than
    /// the spare host RAM. The spare is what the host has past <see cref="HostCopyReserveBytes"/>, so the pinned copies cannot take the
    /// host's RAM.</summary>
    internal static long AutoHostCopyCap(long expertBytes, long budgetBytes, long spareHostBytes)
    {
        long beyond = Math.Max(0, expertBytes - budgetBytes);
        return Math.Min(beyond + beyond / 16, Math.Max(0, spareHostBytes));
    }

    /// <summary>The host RAM the automatic cap may take: the RAM available, plus the bytes the offload's own copies hold (a cap change drops
    /// them), less <see cref="HostCopyReserveBytes"/>. Counting the held bytes keeps the spare the same whether or not the copies
    /// are allocated.</summary>
    internal static long SpareHostBytes(long availableBytes, long heldBytes) => Math.Max(0, availableBytes + heldBytes - HostCopyReserveBytes);

    /// <summary>Recomputes the automatic miss host-copy cap for the cache's budget now, and returns it. The expert bytes the budget does not hold
    /// get copies up to the cap, and the cap never takes more than the host's available RAM less <see cref="HostCopyReserveBytes"/>. Called when
    /// the budget changes (an image tower's reservation lowers it, and its release restores it). A cap fixed by
    /// <see cref="EngineKnobs.MoeExpertHostCopyMb"/> is left alone.</summary>
    public static long RefreshMissHostCopies(MoeExpertOffload offload)
    {
        ArgumentNullException.ThrowIfNull(offload);
        if (offload.CacheBase is not CudaExpertCache cache) return 0;
        if (cache.AutoHostCopyExpertBytes <= 0) return cache.HostCopyCapBytes;
        long available = SpareHostBytes(HostMemoryInfo.AvailableBytes() ?? 0, cache.HostCopyBytesHeld);
        long cap = AutoHostCopyCap(cache.AutoHostCopyExpertBytes, cache.BudgetBytes, available);
        long before = cache.HostCopyCapBytes;
        if (cap != before)
        {
            cache.HostCopyCapBytes = cap;
            Logs.Info($"[CudaMoeOffload] Miss host copies: cap {before >> 20} → {cap >> 20} MB for a {cache.BudgetBytes >> 20} MB budget "
                + $"({available >> 20} MB of host RAM spare past the {HostCopyReserveBytes >> 30} GB reserve).");
        }
        return cap;
    }

    /// <summary>Creates an offload with no CPU runner: the cache holds the experts it can, and every miss runs on the device from a copy
    /// uploaded for that call. For experts the packed CPU kernels cannot read, such as block-FP8 ones, or an activation they do not run.
    /// Every expert tensor is kept out of the backend's auto-promotion, as in <see cref="Create"/>.</summary>
    /// <param name="backend">The device the cache lives on.</param>
    /// <param name="budgetBytes">Device bytes the cache may hold.</param>
    /// <param name="expertTensors">Every routed expert projection of the model.</param>
    public static MoeExpertOffload CreateDeviceOnly(CudaBackend backend, long budgetBytes, IEnumerable<Tensor> expertTensors)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(expertTensors);
        CudaExpertCache cache = new(backend, budgetBytes);
        try
        {
            if (backend.StreamingCache is CudaStreamingWeightCache streaming)
                streaming.ExcludeFromAutoPromotion(expertTensors);
            return CreateOffload(cache, host: null);
        }
        catch
        {
            cache.Dispose();
            throw;
        }
    }
}
