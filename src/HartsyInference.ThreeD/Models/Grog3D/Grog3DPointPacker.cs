using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Geometry.Ops;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The points a Grog3D flow reads, per voxel of its lattice over the scene cube (<c>select</c>, <c>pack</c> and their helpers in <c>grog3d/utils/points.py</c>): a crowded
/// voxel is thinned to <see cref="Grog3DPackOptions.FpsPoints"/> candidates by farthest-point sampling, every voxel keeps its most confident points, and each point becomes 31
/// channels: RGB, bounded confidence, the cube position in <c>[-1, 1]</c> and a sinusoidal embedding of that position.</summary>
public static class Grog3DPointPacker
{
    private const int SinusoidalChannels = 24;

    /// <summary>Indices (into <paramref name="points"/>) of the points a <paramref name="resolution"/>³ lattice over <paramref name="cube"/> keeps, grouped by voxel in ascending order.</summary>
    /// <param name="points"><c>[N, 3]</c> scene points, NaN where there is none.</param>
    /// <param name="confidence"><c>[N]</c> raw confidence.</param>
    /// <param name="shuffle">The random order the release thins a crowded voxel's points in (<c>torch.randperm</c>), as a permutation of <c>0..n-1</c>; null draws it from a
    /// generator seeded with <paramref name="seed"/>. Which crowded-voxel points are kept depends on it (the sampling starts at the first), so a port can only match the release
    /// where no voxel is crowded or when it is given the release's permutation.</param>
    public static int[] Select(
        ReadOnlySpan<double> points, ReadOnlySpan<float> confidence, Grog3DCube cube, int resolution, Grog3DPackOptions? options = null,
        Func<int, int[]>? shuffle = null, int seed = 0)
    {
        options ??= Grog3DPackOptions.Release;
        options.Validate();
        int n = confidence.Length;
        CheckPoints(points, n, resolution);
        int cells = checked(resolution * resolution * resolution);
        int[] voxel = new int[n];
        List<int> index = new(n);
        for (int i = 0; i < n; i++)
        {
            if (VoxelId(points.Slice(i * 3, 3), cube, resolution, out voxel[i]) && float.IsFinite(confidence[i]))
            {
                index.Add(i);
            }
        }

        int m = index.Count;
        int[] cellOf = new int[m];
        int[] counts = new int[cells];
        for (int k = 0; k < m; k++)
        {
            cellOf[k] = voxel[index[k]];
            counts[cellOf[k]]++;
        }

        List<int> candidates = new(m), dense = [];
        for (int k = 0; k < m; k++)
        {
            (counts[cellOf[k]] > options.FpsPoints ? dense : candidates).Add(k);
        }

        if (dense.Count > 0)
        {
            candidates.AddRange(FpsCandidates(points, index, cellOf, dense, options, shuffle ?? (length => SeededPermutation(length, seed))));
        }

        int[] candidateCells = new int[candidates.Count];
        float[] candidateConfidence = new float[candidates.Count];
        for (int c = 0; c < candidates.Count; c++)
        {
            candidateCells[c] = cellOf[candidates[c]];
            candidateConfidence[c] = confidence[index[candidates[c]]];
        }

        int[] order = ConfidenceOrder(candidateCells, candidateConfidence, cells, options.MaxPointsPerVoxel);
        int[] selected = new int[order.Length];
        for (int o = 0; o < order.Length; o++)
        {
            selected[o] = index[candidates[order[o]]];
        }

        return selected;
    }

    /// <summary>The kept points of a <paramref name="resolution"/>³ lattice over <paramref name="cube"/> as <see cref="Grog3DPackedPoints"/>.</summary>
    /// <param name="rgb"><c>[N, 3]</c> pixel colours in <c>[0, 1]</c>.</param>
    /// <param name="shuffle">As in <see cref="Select"/>.</param>
    public static Grog3DPackedPoints Pack(
        ReadOnlySpan<double> points, ReadOnlySpan<float> confidence, ReadOnlySpan<float> rgb, Grog3DCube cube, int resolution, Grog3DPackOptions? options = null,
        Func<int, int[]>? shuffle = null, int seed = 0)
    {
        if (rgb.Length != confidence.Length * 3)
        {
            throw new ArgumentException($"Expected {confidence.Length} colours; got {rgb.Length / 3}.", nameof(rgb));
        }

        int[] keep = Select(points, confidence, cube, resolution, options, shuffle, seed);
        int cells = resolution * resolution * resolution;
        List<(int Cell, int Source)> rows = new(keep.Length);
        foreach (int source in keep)
        {
            ReadOnlySpan<double> p = points.Slice(source * 3, 3);
            ReadOnlySpan<float> c = rgb.Slice(source * 3, 3);
            if (VoxelId(p, cube, resolution, out int cell) && float.IsFinite(confidence[source]) && float.IsFinite(c[0]) && float.IsFinite(c[1]) && float.IsFinite(c[2]))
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
                double unit = (points[source * 3 + a] - Lo(cube, a)) / cube.Side;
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

    private static float Lo(Grog3DCube cube, int axis) => axis == 0 ? cube.LoX : axis == 1 ? cube.LoY : cube.LoZ;

    private static void CheckPoints(ReadOnlySpan<double> points, int n, int resolution)
    {
        if (points.Length != n * 3)
        {
            throw new ArgumentException($"Expected {n} points; got {points.Length / 3.0}.", nameof(points));
        }

        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(resolution, 0);
    }

    /// <summary>True when the point lies in the cube; <paramref name="cell"/> is its flat x-major voxel (<c>voxel_ids</c>).</summary>
    private static bool VoxelId(ReadOnlySpan<double> p, Grog3DCube cube, int resolution, out int cell)
    {
        cell = 0;
        if (!double.IsFinite(p[0]) || !double.IsFinite(p[1]) || !double.IsFinite(p[2]))
        {
            return false;
        }

        long id = 0;
        for (int a = 0; a < 3; a++)
        {
            double unit = (p[a] - Lo(cube, a)) / cube.Side;
            double c = Math.Floor(unit * resolution);
            if (!(c >= 0 && c < resolution))
            {
                return false;
            }

            id = id * resolution + (long)c;
        }

        cell = (int)id;
        return true;
    }

    /// <summary>Each voxel's <paramref name="keep"/> most confident points, grouped by voxel: the positions of <paramref name="cells"/> in an exact stable order of
    /// <c>voxel, descending confidence, position</c> (<c>confidence_order</c>).</summary>
    private static int[] ConfidenceOrder(int[] voxels, float[] confidence, int cells, int keep)
    {
        int n = voxels.Length;
        long[] keys = new long[n];
        for (int i = 0; i < n; i++)
        {
            int bits = BitConverter.SingleToInt32Bits(MathF.Max(confidence[i], 0f));
            keys[i] = ((long)voxels[i] << 31) | (uint)(0x7FFFFFFF - bits);
        }

        int[] order = new int[n];
        for (int i = 0; i < n; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (a, b) => keys[a] != keys[b] ? keys[a].CompareTo(keys[b]) : a.CompareTo(b));
        int[] counts = new int[cells];
        foreach (int v in voxels)
        {
            counts[v]++;
        }

        long[] starts = new long[cells];
        long running = 0;
        for (int c = 0; c < cells; c++)
        {
            starts[c] = running;
            running += counts[c];
        }

        List<int> kept = new(n);
        for (int position = 0; position < n; position++)
        {
            if (position - starts[voxels[order[position]]] < keep)
            {
                kept.Add(order[position]);
            }
        }

        return [.. kept];
    }

    /// <summary>Up to <see cref="Grog3DPackOptions.FpsPoints"/> farthest-point samples of each crowded voxel (<c>_fps_candidates</c>): the crowded points are shuffled, grouped
    /// by voxel in a stable order, a group beyond <see cref="Grog3DPackOptions.FpsMaxGroup"/> is cut to that many, and the sampling starts at the group's first point.</summary>
    private static List<int> FpsCandidates(
        ReadOnlySpan<double> points, List<int> index, int[] cellOf, List<int> crowded, Grog3DPackOptions options, Func<int, int[]> shuffle)
    {
        int[] permutation = shuffle(crowded.Count);
        if (permutation.Length != crowded.Count)
        {
            throw new ArgumentException($"The shuffle returned {permutation.Length} positions for {crowded.Count} points.");
        }

        int[] members = [.. permutation.Select(p => crowded[p]).Select((k, position) => (k, position)).OrderBy(x => cellOf[x.k]).ThenBy(x => x.position).Select(x => x.k)];
        List<int> chosen = [];
        for (int start = 0; start < members.Length;)
        {
            int end = start;
            while (end < members.Length && cellOf[members[end]] == cellOf[members[start]])
            {
                end++;
            }

            int length = Math.Min(end - start, options.FpsMaxGroup);
            float[] cloud = new float[length * 3];
            for (int i = 0; i < length; i++)
            {
                for (int a = 0; a < 3; a++)
                {
                    cloud[i * 3 + a] = (float)points[index[members[start + i]] * 3 + a];
                }
            }

            foreach (int picked in SurfaceSampler.FarthestPointIndices(cloud, options.FpsPoints))
            {
                chosen.Add(members[start + picked]);
            }

            start = end;
        }

        return chosen;
    }

    private static int[] SeededPermutation(int length, int seed)
    {
        Random random = new(seed);
        int[] permutation = new int[length];
        for (int i = 0; i < length; i++)
        {
            permutation[i] = i;
        }

        for (int i = length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (permutation[i], permutation[j]) = (permutation[j], permutation[i]);
        }

        return permutation;
    }
}
