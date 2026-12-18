namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>One level of the shape VAE decoder as it is about to run: how many voxels enter it, how wide they are and what the level's weights take on the device. The decoder reports it
/// before the level's blocks, so a caller can stop with a clear message when <see cref="ShapeVaeMemory.LevelUpperBound"/> exceeds the memory left, instead of ending in an out-of-memory error.</summary>
/// <param name="Level">0 for the coarse grid the latent lives on; each level doubles the resolution.</param>
/// <param name="Voxels">Voxels entering the level.</param>
/// <param name="Channels">Feature width inside the level.</param>
/// <param name="NextChannels">Width after the level's upsample step; 0 on the last level, which has none.</param>
/// <param name="Blocks">ConvNeXt blocks in the level.</param>
/// <param name="Resolution">Edge of the level's grid, in voxels.</param>
/// <param name="WeightBytes">What the level's blocks and its upsample step hold in float32 on the device (the convolution weights are expanded to one matrix per kernel offset).</param>
/// <param name="OutputChannels">Width of the output head, on the last level (which runs it); 0 elsewhere.</param>
public readonly record struct ShapeVaeLevel(
    int Level, int Voxels, int Channels, int NextChannels, int Blocks, int Resolution, long WeightBytes = 0, int OutputChannels = 0);
