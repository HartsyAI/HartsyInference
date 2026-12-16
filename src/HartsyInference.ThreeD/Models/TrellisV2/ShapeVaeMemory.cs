using System.Text;

namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>An upper bound of the F32 working memory of one level of the shape VAE decoder, and a projection of how many voxels the later levels will hold. Planning aids, not measurements:
/// the bound counts every buffer a level can have alive at once, so a run that fits the bound fits for certain and one that does not may still fit.</summary>
public static class ShapeVaeMemory
{
    /// <summary>Bytes of the neighbour table a submanifold 3×3×3 convolution keeps per voxel (27 int offsets).</summary>
    private const long NeighbourBytesPerVoxel = 27 * sizeof(int);

    /// <summary>The most memory <paramref name="level"/> needs at once, in bytes. A ConvNeXt block holds its input, the convolution output, the normalised copy and the hidden and activated
    /// MLP tensors (<see cref="ShapeVaeKeyMap.ConvNeXtMlpRatio"/> times as wide): <c>(3 + 2 · ratio)</c> features per voxel. The upsample step holds its input and the channel-to-space
    /// output of <c>8 · NextChannels</c> features per voxel twice (before and after the second convolution), and the subdivision logits.</summary>
    public static long LevelUpperBound(ShapeVaeLevel level)
    {
        long voxels = level.Voxels;
        long block = level.Blocks > 0 ? (3L + 2 * ShapeVaeKeyMap.ConvNeXtMlpRatio) * level.Channels : 0;
        long up = level.NextChannels > 0 ? level.Channels + 2L * ShapeVaeSubdivisions.Children * level.NextChannels + ShapeVaeSubdivisions.Children : 0;
        return voxels * (Math.Max(block, up) * sizeof(float) + NeighbourBytesPerVoxel);
    }

    /// <summary>Whether <paramref name="level"/>'s bound fits in <paramref name="availableBytes"/>. A device that reports no memory (zero or less) is never refused.</summary>
    public static bool Fits(ShapeVaeLevel level, long availableBytes) => availableBytes <= 0 || LevelUpperBound(level) <= availableBytes;

    /// <summary>The levels of a decoder over <paramref name="coarseVoxels"/> voxels on the first level, with the voxels of every later level taken as <paramref name="growth"/> times the one before
    /// (a surface grows 4× per doubling of the resolution, a volume 8×), capped by the grid. A table for logs: the measured counts replace the projection level by level during a run.</summary>
    public static IReadOnlyList<ShapeVaeLevel> Project(ShapeVaeDecoderConfig config, int coarseVoxels, int coarseResolution, double growth)
    {
        ArgumentNullException.ThrowIfNull(config);
        int[] channels = config.ModelChannels;
        List<ShapeVaeLevel> levels = [];
        double voxels = coarseVoxels;
        for (int i = 0; i < channels.Length; i++)
        {
            long resolution = (long)coarseResolution << i;
            double cap = (double)resolution * resolution * resolution;
            levels.Add(new ShapeVaeLevel(i, (int)Math.Min(int.MaxValue, Math.Min(voxels, cap)), channels[i], i < channels.Length - 1 ? channels[i + 1] : 0, config.NumBlocks[i], (int)resolution));
            voxels = Math.Min(voxels * growth, cap * 8);
        }

        return levels;
    }

    /// <summary>A table of <paramref name="levels"/> with the bound of each, for logs.</summary>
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
