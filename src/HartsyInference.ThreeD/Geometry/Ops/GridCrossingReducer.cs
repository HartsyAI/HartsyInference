namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// Reduces <see cref="GridCrossingRecords"/> to one row per occupied cell (the release's <c>crossings_to_occupancy</c>): the cells in lattice order, the mean
/// crossing position of each and the OR of its edge flags. Records are summed in their stored order, so the result is a pure function of the input.
/// </summary>
public static class GridCrossingReducer
{
    // Record index in the low bits of the sort key, cell index above it.
    private const int IndexBits = 36;

    /// <summary>Reduces the records. Records whose cell lies outside the grid (key -1) are dropped.</summary>
    public static CrossingCells Reduce(GridCrossingRecords records)
    {
        ArgumentNullException.ThrowIfNull(records);
        int resolution = records.Resolution;
        long cells = (long)resolution * resolution * resolution;
        if (cells > 1L << (63 - IndexBits))
        {
            throw new ArgumentOutOfRangeException(nameof(records), $"A {resolution}^3 grid has too many cells to reduce in one pass.");
        }

        int total = records.Count;
        int kept = 0;
        for (int i = 0; i < total; i++)
        {
            if (records.Keys[i] >= 0)
            {
                kept++;
            }
        }

        // Sorting (cell, record index) pairs as one integer gives the cells in lattice order with the records of each cell in their original order.
        long[] order = new long[kept];
        int w = 0;
        for (int i = 0; i < total; i++)
        {
            if (records.Keys[i] >= 0)
            {
                order[w++] = (records.Keys[i] << IndexBits) | (uint)i;
            }
        }

        Array.Sort(order);
        int n = 0;
        for (int i = 0; i < kept; i++)
        {
            if (i == 0 || (order[i] >> IndexBits) != (order[i - 1] >> IndexBits))
            {
                n++;
            }
        }

        int[] coords = new int[n * 3];
        float[] mean = new float[n * 3];
        bool[] flags = new bool[n * 3];
        int[] counts = new int[n];
        int row = -1;
        long previous = -1;
        long mask = (1L << IndexBits) - 1;
        for (int i = 0; i < kept; i++)
        {
            long key = order[i] >> IndexBits;
            int record = (int)(order[i] & mask);
            if (key != previous)
            {
                previous = key;
                row++;
                coords[row * 3] = (int)(key / ((long)resolution * resolution));
                coords[row * 3 + 1] = (int)(key / resolution % resolution);
                coords[row * 3 + 2] = (int)(key % resolution);
            }

            mean[row * 3] += records.Points[record * 3];
            mean[row * 3 + 1] += records.Points[record * 3 + 1];
            mean[row * 3 + 2] += records.Points[record * 3 + 2];
            counts[row]++;
            sbyte axis = records.FlagAxis[record];
            if (axis >= 0)
            {
                flags[row * 3 + axis] = true;
            }
        }

        for (int r = 0; r < n; r++)
        {
            float count = counts[r];
            mean[r * 3] /= count;
            mean[r * 3 + 1] /= count;
            mean[r * 3 + 2] /= count;
        }

        return new CrossingCells(coords, mean, flags, counts, resolution);
    }
}
