using System.Text;
using HartsyInference.Core.Sparse;

namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>What a level of the shape VAE decoder needs on the device, from its voxel count: the level's weights, every activation the level holds at once (read off
/// <see cref="ShapeVaeConvNeXtBlock"/> and <see cref="ShapeVaeChannelToSpatialBlock"/>), the neighbour tables and coordinates of the sparse convolutions, and the convolution's bounded temporaries.
/// The upsample step is taken at its largest growth (every voxel keeps all eight children), so the bound holds for any subdivision the logits pick. It is checked against peaks measured on a
/// real scene (<c>Grog3DDecodePeakTests</c>); a change to a block's tensors must change it.</summary>
public static class ShapeVaeMemory
{
    private const int Float = sizeof(float);
    private const long NeighbourBytesPerVoxel = 27 * sizeof(int), CoordinateBytesPerVoxel = 4 * sizeof(int);

    /// <summary>The bounded temporaries of a sparse convolution (gathered rows and GEMM output, each in chunks of <see cref="SparseOps.RulebookChunkBytes"/>), counted three times.</summary>
    public const long ConvolutionWorkspaceBytes = 3 * SparseOps.RulebookChunkBytes;

    /// <summary>The device memory <paramref name="level"/> can need at most, in bytes.</summary>
    public static long LevelUpperBound(ShapeVaeLevel level)
    {
        long voxels = level.Voxels, channels = level.Channels;
        int ratio = ShapeVaeKeyMap.ConvNeXtMlpRatio, children = ShapeVaeSubdivisions.Children;
        long floats = 0, structure = CoordinateBytesPerVoxel;
        if (level.Blocks > 0)
        {
            // x, then the convolution's output and its normed copy; later x, the normed input and the hidden layer; then x, the hidden layer and its activation (2 * ratio wide).
            floats = (3L + 2 * ratio) * channels;
            structure = Math.Max(structure, NeighbourBytesPerVoxel + CoordinateBytesPerVoxel);
        }

        if (level.NextChannels > 0)
        {
            // x, the skip, the activated expansion, the second convolution's output and its biased copy, all at eight children per voxel; and the subdivision logits.
            floats = Math.Max(floats, channels + 4L * children * level.NextChannels + children);
            structure = Math.Max(structure, (NeighbourBytesPerVoxel + CoordinateBytesPerVoxel) * (1 + children));
        }
        else
        {
            // the output norm and head: x and its normed copy, then the head's rows.
            floats = Math.Max(floats, 2 * channels + Math.Max(level.OutputChannels, 1));
        }

        return level.WeightBytes + voxels * (floats * Float + structure) + ConvolutionWorkspaceBytes;
    }

    /// <summary>What each level's weights take in float32 (one entry per level), from the checkpoint's own tensor list: the sparse convolutions are expanded to one matrix per kernel offset
    /// but keep their element count. The input projection counts with level 0 and the output head with the last level.</summary>
    public static long[] LevelWeightBytes(ShapeVaeDecoderConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        long[] bytes = new long[config.ModelChannels.Length];
        foreach (ShapeVaeKeyMap.TensorSpec spec in ShapeVaeKeyMap.Decoder(config))
        {
            string[] parts = spec.CheckpointKey.Split('.');
            long size = spec.Shape.Aggregate(1L, (a, b) => a * b) * Float;
            if (parts.Length > 2 && parts[0] == "blocks" && int.TryParse(parts[1], out int level) && level < bytes.Length)
            {
                bytes[level] += size;
            }
            else if (parts[0] == "from_latent")
            {
                bytes[0] += size;
            }
            else if (parts[0] == "output_layer")
            {
                bytes[^1] += size;
            }
        }

        return bytes;
    }

    /// <summary>Whether <see cref="LevelUpperBound"/> of <paramref name="level"/> fits in <paramref name="availableBytes"/>. A device that reports nothing (0 or less) is never refused.</summary>
    public static bool Fits(ShapeVaeLevel level, long availableBytes) => availableBytes <= 0 || LevelUpperBound(level) <= availableBytes;

    /// <summary>The levels of a decode that starts from <paramref name="coarseVoxels"/> cells of a <paramref name="coarseResolution"/>-cubed lattice, if every level holds
    /// <paramref name="growth"/> times the voxels of the one before (a surface grows about 4x per doubling, a volume 8x), each capped at what its grid holds.</summary>
    public static IReadOnlyList<ShapeVaeLevel> Project(ShapeVaeDecoderConfig config, int coarseVoxels, int coarseResolution, double growth)
    {
        ArgumentNullException.ThrowIfNull(config);
        int[] channels = config.ModelChannels;
        long[] weights = LevelWeightBytes(config);
        List<ShapeVaeLevel> levels = [];
        double voxels = coarseVoxels;
        for (int i = 0; i < channels.Length; i++)
        {
            long resolution = (long)coarseResolution << i;
            double cap = (double)resolution * resolution * resolution;
            bool last = i == channels.Length - 1;
            levels.Add(new ShapeVaeLevel(
                i, (int)Math.Min(int.MaxValue, Math.Min(voxels, cap)), channels[i], last ? 0 : channels[i + 1], config.NumBlocks[i], (int)resolution, weights[i], last ? config.OutputChannels : 0));
            voxels = Math.Min(voxels * growth, cap * 8);
        }

        return levels;
    }

    /// <summary>The projected levels as a table with the bound of each, for a log.</summary>
    public static string Describe(IReadOnlyList<ShapeVaeLevel> levels)
    {
        StringBuilder text = new();
        text.AppendLine("level  grid   voxels      channels  blocks  bound GB");
        foreach (ShapeVaeLevel level in levels)
        {
            text.AppendLine($"{level.Level,5}  {level.Resolution,4}  {level.Voxels,10}  {level.Channels,8}  {level.Blocks,6}  {LevelUpperBound(level) / (1024.0 * 1024 * 1024),8:F2}");
        }

        return text.ToString().TrimEnd();
    }
}
