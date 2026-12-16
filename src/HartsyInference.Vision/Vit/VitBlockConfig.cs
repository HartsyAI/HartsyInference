namespace HartsyInference.Vision.Vit;

/// <summary>The MLP activation of a <see cref="VitBlock"/>.</summary>
public enum VitActivation
{
    /// <summary>Exact erf GELU (<c>nn.GELU()</c>, SAM and SigLIP).</summary>
    GeluErf,

    /// <summary>OpenAI CLIP's <c>x·sigmoid(1.702·x)</c>.</summary>
    QuickGelu,
}

/// <summary>Names of one block's tensors, relative to the block prefix. A fused <c>qkv</c> projection is expected (rows
/// ordered q, k, v).</summary>
/// <param name="Norm1">Attention-side LayerNorm, without the <c>.weight</c>/<c>.bias</c> suffix.</param>
/// <param name="Qkv">Fused q/k/v projection.</param>
/// <param name="Proj">Attention output projection.</param>
/// <param name="Norm2">MLP-side LayerNorm.</param>
/// <param name="Fc1">MLP up projection.</param>
/// <param name="Fc2">MLP down projection.</param>
/// <param name="RelPosH">Height relative-position table (<c>attn.rel_pos_h</c>); null when the block has none.</param>
/// <param name="RelPosW">Width relative-position table; null when the block has none.</param>
public sealed record VitBlockKeys(string Norm1, string Qkv, string Proj, string Norm2, string Fc1, string Fc2,
    string? RelPosH = null, string? RelPosW = null)
{
    /// <summary>SAM / ViTDet naming: <c>norm1</c>, <c>attn.qkv</c>, <c>attn.proj</c>, <c>mlp.lin1</c>, <c>mlp.lin2</c> and the
    /// decomposed relative-position tables.</summary>
    public static VitBlockKeys Sam { get; } = new("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.lin1", "mlp.lin2",
        "attn.rel_pos_h", "attn.rel_pos_w");

    /// <summary>CLIP-with-fused-qkv naming (DeepEncoder's CLIP-L): <c>layer_norm1</c>, <c>self_attn.qkv_proj</c>,
    /// <c>self_attn.out_proj</c>, <c>mlp.fc1</c>, <c>mlp.fc2</c>; no relative positions.</summary>
    public static VitBlockKeys ClipFused { get; } = new("layer_norm1", "self_attn.qkv_proj", "self_attn.out_proj", "layer_norm2",
        "mlp.fc1", "mlp.fc2");
}

/// <summary>Shape and behaviour of one pre-norm ViT block: <c>x + attn(norm1(x))</c> then <c>x + mlp(norm2(x))</c>.</summary>
/// <param name="Dim">Model width.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="MlpHidden">MLP inner width.</param>
/// <param name="NormEps">LayerNorm epsilon.</param>
/// <param name="Activation">MLP activation.</param>
/// <param name="Window">Window edge in tokens; 0 attends over the whole grid. A grid that is not a multiple of the window is
/// zero-padded after <c>norm1</c>, and the padded tokens take part in attention as keys (the ViTDet / SAM behaviour).</param>
/// <param name="RelPosGrid">Grid edge the relative-position tables were trained for (the window edge for a windowed block); 0 for a
/// block without relative positions. A table of another length is linearly resampled, as SAM does at a larger input.</param>
public sealed record VitBlockConfig(int Dim, int Heads, int MlpHidden, float NormEps, VitActivation Activation, int Window = 0,
    int RelPosGrid = 0)
{
    /// <summary>Width of one head.</summary>
    public int HeadDim => Dim / Heads;

    /// <summary>True when the block adds decomposed relative positions to its attention scores.</summary>
    public bool UsesRelPos => RelPosGrid > 0;
}
