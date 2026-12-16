namespace HartsyInference.Vision.Vit;

/// <summary>Shape of a SAM-style (ViTDet) image encoder: patch embedding, learned absolute positions, windowed blocks with global blocks at
/// fixed depths, a conv neck, and optional stride-2 convs after it.</summary>
/// <param name="PatchSize">Patch edge in pixels.</param>
/// <param name="EmbedDim">Trunk width.</param>
/// <param name="Depth">Number of blocks.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="MlpRatio">MLP width as a multiple of <paramref name="EmbedDim"/>.</param>
/// <param name="Window">Window edge of the windowed blocks.</param>
/// <param name="GlobalBlocks">Indices of the blocks that attend over the whole grid.</param>
/// <param name="NeckChannels">Width after the neck.</param>
/// <param name="DownsampleChannels">Output width of each stride-2 3×3 conv after the neck (SAM-for-OCR uses 512 then 1024); empty for none.</param>
public sealed record SamVitConfig(int PatchSize, int EmbedDim, int Depth, int Heads, int MlpRatio, int Window,
    IReadOnlyList<int> GlobalBlocks, int NeckChannels, IReadOnlyList<int> DownsampleChannels)
{
}
