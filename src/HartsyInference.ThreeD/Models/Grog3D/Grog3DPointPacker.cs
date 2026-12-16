using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.TrellisV2;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The points a Grog3D flow reads, per voxel of its lattice over the scene cube (<c>pack</c> of <c>grog3d/utils/points.py</c>): which points a voxel keeps is
/// <see cref="VoxelPointSelector"/>'s, and each kept point becomes 31 channels here: RGB, bounded confidence, the cube position in <c>[-1, 1]</c> and a sinusoidal embedding of that position.</summary>
public static class Grog3DPointPacker
{
    private const int SinusoidalChannels = 24;

    /// <summary>The kept points of a <paramref name="resolution"/>³ lattice over <paramref name="cube"/> as <see cref="Grog3DPackedPoints"/>.</summary>
    /// <param name="points"><c>[N, 3]</c> scene points, NaN where there is none.</param>
    /// <param name="confidence"><c>[N]</c> raw confidence.</param>
    /// <param name="rgb"><c>[N, 3]</c> pixel colours in <c>[0, 1]</c>.</param>
    /// <param name="options">The per-voxel limits; null for <see cref="Grog3DRelease.PointSelection"/>.</param>
    /// <param name="shuffle">As in <see cref="VoxelPointSelector.Select"/>. The release thins a crowded voxel in <c>torch.randperm</c> order, so a port matches it only where no voxel is
    /// crowded or when given the release's permutation.</param>
    public static Grog3DPackedPoints Pack(
        ReadOnlySpan<double> points, ReadOnlySpan<float> confidence, ReadOnlySpan<float> rgb, PaddedCube cube, int resolution, VoxelSelectOptions? options = null,
        Func<int, int[]>? shuffle = null, int seed = 0, CancellationToken cancellationToken = default)
    {
        if (rgb.Length != confidence.Length * 3)
        {
            throw new ArgumentException($"Expected {confidence.Length} colours; got {rgb.Length / 3}.", nameof(rgb));
        }

        int[] keep = VoxelPointSelector.Select(points, confidence, cube, resolution, options ?? Grog3DRelease.PointSelection, shuffle, seed, cancellationToken);
        int cells = resolution * resolution * resolution;
        List<(int Cell, int Source)> rows = new(keep.Length);
        foreach (int source in keep)
        {
            ReadOnlySpan<double> p = points.Slice(source * 3, 3);
            ReadOnlySpan<float> c = rgb.Slice(source * 3, 3);
            if (cube.TryVoxelId(p, resolution, out int cell) && float.IsFinite(confidence[source]) && float.IsFinite(c[0]) && float.IsFinite(c[1]) && float.IsFinite(c[2]))
            {
                rows.Add((cell, source));
            }
        }

        // a stable sort by voxel; the selection already groups by voxel, so this keeps its order
        (int Cell, int Source)[] sorted = [.. rows.Select((row, position) => (row, position)).OrderBy(x => x.row.Cell).ThenBy(x => x.position).Select(x => x.row)];
        int[] lengths = new int[cells];
        float[] features = new float[sorted.Length * Trellis2PointConditioningConfig.PointFeatureChannels];
        float[] frequencies = Frequencies(resolution);
        for (int r = 0; r < sorted.Length; r++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            (int cell, int source) = sorted[r];
            lengths[cell]++;
            Span<float> row = features.AsSpan(r * Trellis2PointConditioningConfig.PointFeatureChannels, Trellis2PointConditioningConfig.PointFeatureChannels);
            for (int a = 0; a < 3; a++)
            {
                row[a] = Math.Clamp(rgb[source * 3 + a], 0f, 1f);
            }

            row[3] = BoundedConfidence(confidence[source]);
            Span<float> position = [0f, 0f, 0f];
            for (int a = 0; a < 3; a++)
            {
                double unit = (points[source * 3 + a] - cube.Lo(a)) / cube.Side;
                position[a] = (float)(2.0 * unit - 1.0);
                row[4 + a] = position[a];
            }

            PositionSinusoids(position, resolution, frequencies, row[7..]);
        }

        return new Grog3DPackedPoints(features, lengths);
    }

    /// <summary>Raw VGGT confidence mapped to <c>[0, 1)</c> (<c>bounded_confidence</c>).</summary>
    public static float BoundedConfidence(float confidence)
    {
        float logged = MathF.Log(MathF.Max(confidence, 1f));
        return logged / (1f + logged);
    }

    private static float[] Frequencies(int resolution)
    {
        // exp(linspace(log(low), log(pi), 4)) in float32, with torch's two-sided linspace
        const int count = SinusoidalChannels / 2 / 3;
        float low = (float)Math.Log(Math.Min(Math.PI, 2.0 * Math.PI / resolution)), high = (float)Math.Log(Math.PI);
        float step = (high - low) / (count - 1);
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = MathF.Exp(i < count / 2 ? low + step * i : high - step * (count - i - 1));
        }

        return result;
    }

    private static void PositionSinusoids(ReadOnlySpan<float> position, int resolution, float[] frequencies, Span<float> destination)
    {
        int per = frequencies.Length;
        float scale = (float)(resolution / 2.0);
        for (int a = 0; a < 3; a++)
        {
            float centered = position[a] * scale;
            for (int f = 0; f < per; f++)
            {
                float phase = centered * frequencies[f];
                destination[a * per + f] = MathF.Sin(phase);
                destination[3 * per + a * per + f] = MathF.Cos(phase);
            }
        }
    }
}
