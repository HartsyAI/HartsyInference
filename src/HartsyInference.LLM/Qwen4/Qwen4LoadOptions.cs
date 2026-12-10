namespace HartsyInference.LLM.Qwen4;

/// <summary>How a Qwen4 load keeps its weights on the devices.</summary>
public sealed record Qwen4LoadOptions
{
    /// <summary>Keep each stage's weights on its device (non-expert weights only for a stage flagged in
    /// <see cref="OffloadedStages"/>). Without it every weight uploads lazily on first use and is never released — on CUDA a
    /// caller must then attach a <c>MoeExpertOffload</c> (<see cref="Transformer.IExpertOffloadTarget.AttachExpertOffload"/>) before the first
    /// forward, or the routed experts accumulate until the device is out of memory; a split placement requires it on.</summary>
    public bool ResidentWeights { get; init; }

    /// <summary>With <see cref="ResidentWeights"/>, upload every resident weight during the load instead of on first use. Without it the
    /// weights still upload on first use. The device budget is checked either way.</summary>
    public bool PreloadExperts { get; init; }

    /// <summary>Per-stage flags aligned to the placement's stages: a true stage keeps only its non-expert weights in
    /// the resident budget — its routed experts are governed by the <c>MoeExpertOffload</c> the caller attaches after the
    /// load, which holds what fits on the device and runs the rest on the host. Null means no stage offloads.</summary>
    public IReadOnlyList<bool>? OffloadedStages { get; init; }
}
