namespace HartsyInference.LLM.Transformer;

/// <summary>The RMSNorm a routed expert's output passes through before its routing weight applies.</summary>
public enum ExpertOutputNorm
{
    /// <summary>No norm on a routed row.</summary>
    None,

    /// <summary>Muse Spark: the row is scaled by one <c>[hidden]</c> vector, then RMS-normalized without a weight.</summary>
    ScaleThenRms,

    /// <summary>Ergo: the row is RMS-normalized without a weight, then scaled by the row of an <c>[experts, hidden]</c> weight that belongs to the expert that produced it.</summary>
    RmsThenExpertScale,
}
