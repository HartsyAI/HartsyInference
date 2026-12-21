namespace HartsyInference.ModelAssets.Lora;

/// <summary>What a <see cref="LoraStack"/> does with an <c>int8_tensorwise</c> (± ConvRot) weight it patches.</summary>
public enum LoraInt8Policy
{
    /// <summary>Dequantize, merge in F32 and requantize with a fresh per-row scale (ComfyUI's approach). The default.</summary>
    MergeAndRequantize,

    /// <summary>Leave the int8 bytes and scales as they are and carry the delta as a <see cref="Core.Tensors.LowRankAdjunct"/> every GEMM adds.</summary>
    RuntimeAdjunct,
}
