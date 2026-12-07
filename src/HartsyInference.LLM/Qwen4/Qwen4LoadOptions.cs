namespace HartsyInference.LLM.Qwen4;

/// <summary>How a Qwen4 load keeps its weights on the devices.</summary>
public sealed record Qwen4LoadOptions
{
    /// <summary>Keep each layer's non-expert weights on its device. Without it the routed experts upload lazily and are never
    /// released — a checkpoint this size only fits that way on a device with room to spare; a split placement requires it on.</summary>
    public bool ResidentWeights { get; init; }

    /// <summary>With <see cref="ResidentWeights"/>, upload every resident weight during the load instead of on first use. Without it the
    /// weights still upload on first use. The device budget is checked either way.</summary>
    public bool PreloadExperts { get; init; }

    /// <summary>Per-stage flags aligned to the placement's stages: a true stage keeps only its non-expert weights in
    /// the resident budget — its routed experts are governed by the <c>MoeExpertOffload</c> the caller attaches after the
    /// load, which holds what fits on the device and runs the rest on the host. Null means no stage offloads.</summary>
    public IReadOnlyList<bool>? OffloadedStages { get; init; }
}
