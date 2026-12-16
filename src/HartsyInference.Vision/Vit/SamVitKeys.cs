namespace HartsyInference.Vision.Vit;

/// <summary>Checkpoint key names of a <see cref="SamVitImageEncoder"/> that differ between models, relative to the encoder prefix. The trunk and neck use
/// segment-anything's own names (<c>patch_embed.proj</c>, <c>pos_embed</c>, <c>blocks.N</c>, <c>neck.N</c>).</summary>
/// <param name="DownsampleTemplate">Key of the stride-2 convs without <c>.weight</c>; <c>{0}</c> is replaced by <c>DownsampleFirst + i</c>.</param>
/// <param name="DownsampleFirst">Number in the key of the first stride-2 conv.</param>
public sealed record SamVitKeys(string DownsampleTemplate, int DownsampleFirst);
