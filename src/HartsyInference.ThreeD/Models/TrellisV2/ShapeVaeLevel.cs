namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>One level of the shape VAE decoder as it is about to run: how many voxels enter it and how wide they are. The decoder reports it before the level's blocks, so a caller can
/// stop with a clear message when <see cref="ShapeVaeMemory.LevelUpperBound"/> exceeds the memory left, instead of ending in an out-of-memory error.</summary>
/// <param name="Level">0 for the coarse grid the latent lives on; each level doubles the resolution.</param>
/// <param name="Voxels">Voxels entering the level.</param>
/// <param name="Channels">Feature width inside the level.</param>
/// <param name="NextChannels">Width after the level's upsample step; 0 on the last level, which has none.</param>
/// <param name="Blocks">ConvNeXt blocks in the level.</param>
/// <param name="Resolution">Edge of the level's grid, in voxels.</param>
public readonly record struct ShapeVaeLevel(int Level, int Voxels, int Channels, int NextChannels, int Blocks, int Resolution);
