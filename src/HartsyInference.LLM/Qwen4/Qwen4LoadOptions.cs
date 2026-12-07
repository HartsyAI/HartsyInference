namespace HartsyInference.LLM.Qwen4;

/// <summary>How a Qwen4 load keeps its weights on the devices.</summary>
public sealed record Qwen4LoadOptions
{
    /// <summary>Keep each layer's weights on its device. Off releases routed experts after each use, which only a single device can
    /// afford; a split placement requires it on.</summary>
    public bool ResidentWeights { get; init; }

    /// <summary>With <see cref="ResidentWeights"/>, upload every resident weight (routed experts included) during the load instead of on
    /// first use. Without it the other weights still upload on first use, and each layer's routed experts are placed as grouped allocations
    /// on that layer's first MoE. The device budget is checked either way.</summary>
    public bool PreloadExperts { get; init; }
}
