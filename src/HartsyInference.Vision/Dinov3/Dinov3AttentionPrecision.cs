namespace HartsyInference.Vision.Dinov3;

/// <summary>The precision a DINOv3 encoder's attention may run in. <see cref="Exact"/> is F32 throughout (the default, and what every parity row records);
/// the others let the backend store Q, K, P and V in a 16-bit format and use a fused kernel where it has one (cuDNN SDPA on CUDA), at a precision cost
/// the caller has measured.</summary>
public enum Dinov3AttentionPrecision
{
    /// <summary>F32 storage and arithmetic.</summary>
    Exact,

    /// <summary>F16 storage and multiply; scores and softmax stay F32 where the kernel keeps them so.</summary>
    F16,

    /// <summary>BF16 storage and multiply (F32's range, 8 bits of mantissa).</summary>
    Bf16,
}
