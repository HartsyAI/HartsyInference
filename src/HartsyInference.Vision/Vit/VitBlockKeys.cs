namespace HartsyInference.Vision.Vit;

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
