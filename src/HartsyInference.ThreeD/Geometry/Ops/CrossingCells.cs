namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>One row per occupied cell of <see cref="GridCrossingReducer"/>, in lattice order (x slowest, z fastest).</summary>
/// <param name="Coords">Cell coordinates <c>[N·3]</c>.</param>
/// <param name="MeanPoints">The mean crossing position of each cell <c>[N·3]</c>, in the unit cube <c>[0, 1]</c> (a surface-nets dual vertex).</param>
/// <param name="Intersected">Per cell and axis, whether a flagged crossing lies on that edge <c>[N·3]</c>.</param>
/// <param name="Counts">Records that fell in each cell.</param>
/// <param name="Resolution">Cells per axis.</param>
public sealed record CrossingCells(int[] Coords, float[] MeanPoints, bool[] Intersected, int[] Counts, int Resolution)
{
    /// <summary>The number of occupied cells.</summary>
    public int Count => Counts.Length;
}
