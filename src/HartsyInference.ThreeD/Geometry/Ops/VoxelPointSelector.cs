using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>Thins a scene's points to a bounded few per voxel of a lattice over a <see cref="PaddedCube"/>: a crowded voxel is cut to farthest-point candidates, every voxel then keeps its
/// most confident points.</summary>
public static class VoxelPointSelector
{
    /// <summary>Indices (into <paramref name="points"/>) of the points a <paramref name="resolution"/>³ lattice over <paramref name="cube"/> keeps, grouped by voxel in ascending order.</summary>
    /// <param name="points"><c>[N, 3]</c> scene points, NaN where there is none.</param>
    /// <param name="confidence"><c>[N]</c>.</param>
    /// <param name="shuffle">The random order a crowded voxel's points are thinned in, as a permutation of <c>0..n-1</c> for <c>n</c> points; null draws it from
    /// <see cref="SeededPermutation"/> with <paramref name="seed"/>. Which crowded-voxel points are kept depends on it (the sampling starts at the first).</param>
    public static int[] Select(
        ReadOnlySpan<double> points, ReadOnlySpan<float> confidence, PaddedCube cube, int resolution, VoxelSelectOptions options,
        Func<int, int[]>? shuffle = null, int seed = 0, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        int n = confidence.Length;
        if (points.Length != n * 3)
        {
            throw new ArgumentException($"Expected {n} points; got {points.Length / 3.0}.", nameof(points));
        }

        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(resolution, 0);
        int cells = checked(resolution * resolution * resolution);
        int[] voxel = new int[n];
        List<int> index = new(n);
        for (int i = 0; i < n; i++)
        {
            if (cube.TryVoxelId(points.Slice(i * 3, 3), resolution, out voxel[i]) && float.IsFinite(confidence[i]))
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
            candidates.AddRange(FpsCandidates(points, index, cellOf, dense, options, shuffle ?? (length => SeededPermutation.Create(length, seed)), cancellationToken));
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

    /// <summary>Each voxel's <paramref name="keep"/> most confident points, grouped by voxel: the positions of <paramref name="voxels"/> in an exact stable order of
    /// <c>voxel, descending confidence, position</c>.</summary>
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

    /// <summary>Up to <see cref="VoxelSelectOptions.FpsPoints"/> farthest-point samples of each crowded voxel: the crowded points are shuffled, grouped by voxel in a stable order, a
    /// group beyond <see cref="VoxelSelectOptions.FpsMaxGroup"/> is cut to that many, and the sampling starts at the group's first point. The voxels are independent, so they run in parallel;
    /// the result is in voxel order whatever the schedule.</summary>
    private static List<int> FpsCandidates(
        ReadOnlySpan<double> points, List<int> index, int[] cellOf, List<int> crowded, VoxelSelectOptions options, Func<int, int[]> shuffle, CancellationToken cancellationToken)
    {
        int[] permutation = shuffle(crowded.Count);
        if (permutation.Length != crowded.Count)
        {
            throw new ArgumentException($"The shuffle returned {permutation.Length} positions for {crowded.Count} points.");
        }

        int[] members = [.. permutation.Select(p => crowded[p]).Select((k, position) => (k, position)).OrderBy(x => cellOf[x.k]).ThenBy(x => x.position).Select(x => x.k)];
        List<(int Start, int Length)> groups = [];
        for (int start = 0; start < members.Length;)
        {
            int end = start;
            while (end < members.Length && cellOf[members[end]] == cellOf[members[start]])
            {
                end++;
            }

            groups.Add((start, Math.Min(end - start, options.FpsMaxGroup)));
            start = end;
        }

        // the span cannot cross into the parallel loop: the sampled voxels read a float copy of their own points
        float[][] clouds = new float[groups.Count][];
        for (int g = 0; g < groups.Count; g++)
        {
            (int start, int length) = groups[g];
            float[] cloud = new float[length * 3];
            for (int i = 0; i < length; i++)
            {
                for (int a = 0; a < 3; a++)
                {
                    cloud[i * 3 + a] = (float)points[index[members[start + i]] * 3 + a];
                }
            }

            clouds[g] = cloud;
        }

        int[][] picked = new int[groups.Count][];
        Parallel.For(0, groups.Count, new ParallelOptions { CancellationToken = cancellationToken, MaxDegreeOfParallelism = options.MaxDegreeOfParallelism }, g => picked[g] = SurfaceSampler.FarthestPointIndices(clouds[g], options.FpsPoints));
        List<int> chosen = [];
        for (int g = 0; g < groups.Count; g++)
        {
            foreach (int p in picked[g])
            {
                chosen.Add(members[groups[g].Start + p]);
            }
        }

        return chosen;
    }
}
