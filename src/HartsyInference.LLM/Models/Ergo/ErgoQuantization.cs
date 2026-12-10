namespace HartsyInference.LLM.Models.Ergo;

/// <summary>How an Ergo checkpoint stores its routed-expert stacks; every other weight is BF16 or F32 in both.</summary>
public enum ErgoQuantization
{
    /// <summary>BF16 stacks laid out <c>[experts, in, out]</c> (the <c>Ergo-bf16</c> repository).</summary>
    None,

    /// <summary>Packed MXFP4 stacks laid out <c>[experts, out, in/2]</c> with E8M0 scales per 32 inputs (the <c>Ergo</c> repository).</summary>
    Mxfp4,
}
