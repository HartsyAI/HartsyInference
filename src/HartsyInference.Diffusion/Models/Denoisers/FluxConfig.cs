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

    /// <summary>Whether the timestep embedding also takes a pooled CLIP vector (<c>vector_in</c>; true for Flux.1, false for text-encoder-only models such as Ovis-Image).</summary>
    public bool PooledVector { get; init; } = true;

    /// <summary>Whether every block's MLP is gated (SwiGLU: <c>down(silu(gate(x)) * up(x))</c>, and the single block's MLP half likewise) instead of Flux.1's GELU(tanh) MLP.</summary>
    public bool GatedMlp { get; init; }

    /// <summary>Whether the text features pass through an RMSNorm (<c>context_embedder_norm</c>) before the context projection.</summary>
    public bool ContextNorm { get; init; }

    /// <summary>Epsilon of the context RMSNorm (<see cref="ContextNorm"/>).</summary>
    public float ContextNormEps { get; init; } = 1e-6f;

    /// <summary>RoPE axes that carry the text token index (diffusers' <c>txt_ids</c> columns, ComfyUI's <c>txt_ids_dims</c>). Empty for Flux.1, whose text ids are all zero; <c>[1, 2]</c> for Ovis-Image.</summary>
    public int[] TextPositionAxes { get; init; } = [];

    /// <summary>Whether this is the Schnell-style 4-step distilled configuration, whose short chain amplifies 16-bit rounding so its DiT runs F32. A guidance-free model with a pooled vector is Schnell; a vector-free model is not.</summary>
    public bool DistilledShortChain => !GuidanceEmbed && PooledVector;

    /// <summary>Whether the audited F16 block loop (numerics.ditF16) may run. Off for configurations whose F16 behaviour has not been validated.</summary>
    public bool AllowF16Loop { get; init; } = true;

    /// <summary>How text and image tokens are labelled for RoPE beyond <see cref="TextPositionAxes"/>: Flux's grids start at 0 with a Kontext reference on axis 0 = 1; LongCat's start after the text and carry a modality on axis 0.</summary>
    public FluxPositionIdLayout PositionIds { get; init; } = FluxPositionIdLayout.Flux;

    /// <summary>Key prefix of the timestep embedder in diffusers-named weights: <c>time_text_embed</c> for Flux and Ovis-Image, <c>time_embed</c> for LongCat-Image.</summary>
    public string TimeEmbedKeyPrefix { get; init; } = "time_text_embed";

    /// <summary>LongCat-Image (Meituan, 6B): the Flux block structure at 10 double and 20 single blocks, Qwen2.5-VL context (3584), no pooled vector and no guidance embedding, with LongCat's position ids and a <c>time_embed</c> timestep embedder.</summary>
    public static FluxConfig LongCatImage => new()
    {
        HiddenSize = 3072,
        NumHeads = 24,
        HeadDim = 128,
        Depth = 10,
        DepthSingleBlocks = 20,
        ContextInDim = 3584,
        VecInDim = 0,
        GuidanceEmbed = false,
        PooledVector = false,
        TextPositionAxes = [1, 2],
        PositionIds = FluxPositionIdLayout.LongCat,
        TimeEmbedKeyPrefix = "time_embed",
        // The damped F16 block loop overflows at low sigma on the released weights: with the same input the velocity is finite at sigma 0.9 and above and
        // entirely non-finite at 0.85 and below (2026-12-09, RTX 3060; finite in F32). Which tensor overflows is not found; F16 is about 1.6x faster per forward.
        AllowF16Loop = false,
    };

    /// <summary>Ovis-Image preset (7B: 6 double + 27 single blocks at Flux.1's width, gated MLPs, 2048-wide Qwen3 text features through an RMSNorm, no pooled vector, no guidance embedding, text ids on RoPE axes 1 and 2).</summary>
    public static FluxConfig OvisImage => new()
    {
        HiddenSize = 3072,
        NumHeads = 24,
        HeadDim = 128,
        Depth = 6,
        DepthSingleBlocks = 27,
        ContextInDim = 2048,
        VecInDim = 0,
        GuidanceEmbed = false,
        PooledVector = false,
        GatedMlp = true,
        ContextNorm = true,
        TextPositionAxes = [1, 2],
        AllowF16Loop = false,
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
    /// <summary>Flux.1 and Ovis-Image: image ids are <c>[0, row, col]</c> (a Kontext reference sets axis 0 to 1); text ids per <see cref="FluxConfig.TextPositionAxes"/>.</summary>
    Flux,

    /// <summary>LongCat-Image: text ids are <c>[0, i, i]</c>; the target grid is <c>[1, T + row, T + col]</c> and a reference grid <c>[2, T + row, T + col]</c>, with T the text length.</summary>
    LongCat,
}
