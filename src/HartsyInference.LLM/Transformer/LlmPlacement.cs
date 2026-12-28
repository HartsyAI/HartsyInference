using HartsyInference.Core.Backends;

namespace HartsyInference.LLM.Transformer;

/// <summary>One contiguous decoder-layer range bound to one backend; ranges are [Start, End).</summary>
public sealed record LlmStage(IBackend Backend, int StartLayer, int EndLayer);

/// <summary>A resolved layer-split plan for one model: ordered stages whose ranges tile [0, layerCount); single-stage is today's single-device behavior. The embedding gather is host-side (stage-agnostic); the final norm, lm_head and logits belong to the LAST stage's backend.</summary>
public sealed record LlmPlacement
{
    /// <summary>Ordered pipeline stages; ranges are contiguous, ascending, and tile the full layer stack.</summary>
    public IReadOnlyList<LlmStage> Stages { get; }

    public LlmPlacement(IReadOnlyList<LlmStage> stages)
    {
        ArgumentNullException.ThrowIfNull(stages);
        if (stages.Count == 0)
        {
            throw new ArgumentException("A placement needs at least one stage.", nameof(stages));
        }
        int expectedStart = 0;
        foreach (LlmStage stage in stages)
        {
            ArgumentNullException.ThrowIfNull(stage.Backend);
            if (stage.StartLayer != expectedStart || stage.EndLayer <= stage.StartLayer)
            {
                throw new ArgumentException(
                    $"Stage ranges must be contiguous ascending; got [{stage.StartLayer}, {stage.EndLayer}) after {expectedStart}.",
                    nameof(stages));
            }
            expectedStart = stage.EndLayer;
        }
        Stages = stages;
    }

    /// <summary>Single-device plan covering the whole stack — behaviorally identical to the unstaged path.</summary>
    public static LlmPlacement Single(IBackend backend, int layerCount) =>
        new LlmPlacement([new LlmStage(backend, 0, layerCount)]);

    /// <summary>True when one stage covers everything (no boundary handoffs).</summary>
    public bool IsSingle => Stages.Count == 1;

    /// <summary>The backend that owns the final norm, lm_head, logits, and sampling inputs.</summary>
    public IBackend LastBackend => Stages[^1].Backend;

    /// <summary>Total layers covered.</summary>
    public int LayerCount => Stages[^1].EndLayer;

    /// <summary>Refuses a placement that does not tile exactly <paramref name="layerCount"/> layers.</summary>
    /// <exception cref="ArgumentException">The placement covers a different number of layers.</exception>
    public void RequireCovers(int layerCount, string paramName)
    {
        if (LayerCount != layerCount)
            throw new ArgumentException($"The placement covers {LayerCount} layers; the checkpoint has {layerCount}.", paramName);
    }

    /// <summary>Device bytes a stage's resident weights may take: <paramref name="free"/> less a headroom of 15% of <paramref name="total"/>, at least
    /// 3 GiB, kept for activations and the per-call uploads. With <paramref name="allWeights"/> (every weight preloaded, so none is uploaded during a
    /// forward) the headroom is 5%, at least 4 GiB. Zero when the backend does not report its memory.</summary>
    public static long DeviceBudget(long free, long total, bool allWeights = false)
    {
        if (free <= 0 || total <= 0) return 0;
        return Math.Max(free - DeviceHeadroom(total, allWeights), 0);
    }

    /// <summary>Bytes that a placement must leave outside its resident matrices and cache state.</summary>
    public static long DeviceHeadroom(long total, bool allWeights) =>
        allWeights ? Math.Max(4L << 30, total * 5 / 100) : Math.Max(3L << 30, total * 15 / 100);

    /// <summary>The backend each layer runs on, in layer order: the stage's backend for every layer in its range.</summary>
    public IBackend[] BackendPerLayer()
    {
        IBackend[] perLayer = new IBackend[LayerCount];
        foreach (LlmStage stage in Stages)
        {
            for (int i = stage.StartLayer; i < stage.EndLayer; i++) perLayer[i] = stage.Backend;
        }
        return perLayer;
    }
}
