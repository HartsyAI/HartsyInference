namespace HartsyInference.Vision.Vit;

/// <summary>Checkpoint key names of a <see cref="VitPatchInputTrunk"/>, relative to the trunk prefix.</summary>
/// <param name="ClassEmbedding">Class token.</param>
/// <param name="PositionEmbedding">Position table, one row for the class token and one per patch.</param>
/// <param name="PreNorm">LayerNorm before the blocks, without the <c>.weight</c>/<c>.bias</c> suffix.</param>
/// <param name="Layers">Prefix of the blocks (<c>{Layers}.N.</c>).</param>
/// <param name="Block">Names inside a block.</param>
public sealed record VitPatchInputKeys(string ClassEmbedding, string PositionEmbedding, string PreNorm, string Layers, VitBlockKeys Block)
{
    /// <summary>OpenAI CLIP / Hugging Face naming with a fused qkv: <c>embeddings.class_embedding</c>, <c>embeddings.position_embedding.weight</c>,
    /// <c>pre_layrnorm</c> (the spelling the checkpoints use), <c>transformer.layers</c>.</summary>
    public static VitPatchInputKeys Clip { get; } = new("embeddings.class_embedding", "embeddings.position_embedding.weight", "pre_layrnorm",
        "transformer.layers", VitBlockKeys.ClipFused);
}
