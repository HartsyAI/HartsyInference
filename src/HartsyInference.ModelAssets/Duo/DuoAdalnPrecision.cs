namespace HartsyInference.ModelAssets.Duo;

/// <summary>How an AdaLN table is rounded.</summary>
public enum DuoAdalnPrecision
{
    /// <summary>F32 throughout, which is what the engine's H3 path computes.</summary>
    F32,

    /// <summary>The upstream numerics as read from its code, not compared against an upstream dump: the SiLU of the F32 time embedding rounds to
    /// BF16 before the BF16 <c>adaln_proj</c>, the product accumulates in double and rounds to F32, then to BF16.</summary>
    Bf16Reference,
}
