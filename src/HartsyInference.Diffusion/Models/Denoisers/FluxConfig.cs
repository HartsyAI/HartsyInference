namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Configuration for Flux DiT transformers (Flux.1 Dev, Flux.1 Schnell). Architecture is defined by depth (double-stream blocks) and depth_single_blocks (single-stream blocks).</summary>
public sealed record FluxConfig
{
    /// <summary>Hidden dimension of the transformer (3072 for Flux.1).</summary>
    public required int HiddenSize { get; init; }

    /// <summary>Number of attention heads (24 for Flux.1).</summary>
    public required int NumHeads { get; init; }

    /// <summary>Per-head dimension (128 for Flux.1, = HiddenSize / NumHeads).</summary>
    public int HeadDim { get; init; } = 128;

    /// <summary>Number of double-stream blocks (19 for Flux.1).</summary>
    public required int Depth { get; init; }

    /// <summary>Number of single-stream blocks (38 for Flux.1).</summary>
    public required int DepthSingleBlocks { get; init; }

    /// <summary>Input channels per packed patch (64 = 16 latent channels * 2x2 patch).</summary>
    public int InChannels { get; init; } = 64;

    /// <summary>Output channels per packed patch (64).</summary>
    public int OutChannels { get; init; } = 64;

    /// <summary>T5 text encoder context dimension (4096 for T5-XXL).</summary>
    public int ContextInDim { get; init; } = 4096;

    /// <summary>CLIP pooled vector dimension (768 for CLIP-L).</summary>
    public int VecInDim { get; init; } = 768;

    /// <summary>MLP ratio (4.0 for Flux.1: mlp_dim = hidden * 4).</summary>
    public float MlpRatio { get; init; } = 4.0f;

    /// <summary>RoPE axis dimensions. Must sum to HeadDim. Default: [16, 56, 56].</summary>
    public int[] AxesDim { get; init; } = [16, 56, 56];

    /// <summary>RoPE base frequency (10000).</summary>
    public int Theta { get; init; } = 10000;

    /// <summary>Whether Q/K/V projections have bias (true for Flux.1, false for Flux.2).</summary>
    public bool QkvBias { get; init; } = true;

    /// <summary>Whether to embed guidance scale via MLP (true for Dev, false for Schnell).</summary>
    public bool GuidanceEmbed { get; init; } = true;

    /// <summary>QK-norm RMSNorm epsilon.</summary>
    public float QkNormEps { get; init; } = 1e-6f;

    /// <summary>Whether the timestep embedding adds a pooled-text MLP (<c>time_text_embed.text_embedder</c>, CLIP-L in Flux.1). False for LongCat-Image, whose blocks see the timestep alone and whose embedder is named <c>time_embed</c>.</summary>
    public bool PooledTextEmbed { get; init; } = true;

    /// <summary>How text and image tokens are labelled for RoPE.</summary>
    public FluxPositionIdLayout PositionIds { get; init; } = FluxPositionIdLayout.Flux;

    /// <summary>Forces every transformer GEMM to F32 and skips the F16 block loop. Null keeps Flux's rule: on exactly when there is no guidance embedding (Schnell's 4-step chain amplifies 16-bit rounding).</summary>
    public bool? ForceF32Gemm { get; init; }

    /// <summary>LongCat-Image (Meituan, 6B): the Flux block structure at 10 double and 20 single blocks, Qwen2.5-VL context (3584), no pooled-text branch and no guidance embedding, with LongCat's position ids.</summary>
    public static FluxConfig LongCatImage => new()
    {
        HiddenSize = 3072,
        NumHeads = 24,
        HeadDim = 128,
        Depth = 10,
        DepthSingleBlocks = 20,
        ContextInDim = 3584,
        VecInDim = 0,
        PooledTextEmbed = false,
        GuidanceEmbed = false,
        PositionIds = FluxPositionIdLayout.LongCat,
        ForceF32Gemm = false,
    };

    /// <summary>Flux.1 Dev preset (12B params, guidance embedding, 19+38 blocks).</summary>
    public static FluxConfig Dev => new()
    {
        HiddenSize = 3072,
        NumHeads = 24,
        HeadDim = 128,
        Depth = 19,
        DepthSingleBlocks = 38,
        GuidanceEmbed = true,
    };

    /// <summary>Flux.1 Schnell preset (12B params, no guidance, 19+38 blocks).</summary>
    public static FluxConfig Schnell => new()
    {
        HiddenSize = 3072,
        NumHeads = 24,
        HeadDim = 128,
        Depth = 19,
        DepthSingleBlocks = 38,
        GuidanceEmbed = false,
    };
}

/// <summary>The RoPE position-id layout of a Flux-style transformer.</summary>
public enum FluxPositionIdLayout
{
    /// <summary>Flux.1: text ids are zero, image ids are <c>[0, row, col]</c> (a Kontext reference sets axis 0 to 1).</summary>
    Flux,

    /// <summary>LongCat-Image: text ids are <c>[0, i, i]</c>; the target grid is <c>[1, T + row, T + col]</c> and a reference grid <c>[2, T + row, T + col]</c>, with T the text length.</summary>
    LongCat,
}
