namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// Which of a cell's three edge flags can still emit a dual-grid quad: the flag along axis <c>a</c> needs the cell and its three neighbours at +1 in the other two
/// axes (the four cells that share the edge) to be occupied. The release drops every flag for which one is missing.
/// </summary>
public static class QuadFeasibility
{
    // Per axis, the neighbour offsets of the other three cells of the quad.
    private static readonly int[][][] Spans =
    [
        [[0, 1, 0], [0, 0, 1], [0, 1, 1]],
        [[1, 0, 0], [0, 0, 1], [1, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
    ];

    /// <summary>The flags of <paramref name="cells"/> that stand, <c>[N·3]</c>: the cell's own flag and the occupancy of its quad.</summary>
    /// <param name="cells">Occupied cells in lattice order.</param>
    public static bool[] Filter(CrossingCells cells)
    {
        ArgumentNullException.ThrowIfNull(cells);
        int n = cells.Count;
        int res = cells.Resolution;
        long[] keys = new long[n];
        for (int i = 0; i < n; i++)
        {
            keys[i] = Key(cells.Coords[i * 3], cells.Coords[i * 3 + 1], cells.Coords[i * 3 + 2], res);
        }

        bool[] kept = new bool[n * 3];
        for (int i = 0; i < n; i++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                if (!cells.Intersected[i * 3 + axis])
                {
                    continue;
                }

                bool feasible = true;
                foreach (int[] o in Spans[axis])
                {
                    int x = cells.Coords[i * 3] + o[0];
                    int y = cells.Coords[i * 3 + 1] + o[1];
                    int z = cells.Coords[i * 3 + 2] + o[2];
                    if (x >= res || y >= res || z >= res || Array.BinarySearch(keys, Key(x, y, z, res)) < 0)
                    {
                        feasible = false;
                        break;
                    }
                }

                kept[i * 3 + axis] = feasible;
            }
        }

        return kept;
    }

    private static long Key(int x, int y, int z, int res) => ((long)x * res + y) * res + z;
}
