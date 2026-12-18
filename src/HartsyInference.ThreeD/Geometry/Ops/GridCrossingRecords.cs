namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>The raw crossing records of <see cref="GridCrossings"/>: four per crossing, one for each cell that shares the crossed grid edge.</summary>
public sealed class GridCrossingRecords
{
    /// <param name="keys">Linear cell index <c>(x * resolution + y) * resolution + z</c> of each record.</param>
    /// <param name="flagAxis">The edge axis flagged on that record's cell, or -1 when the record sets no flag.</param>
    /// <param name="points">The crossing position of each record, <c>[N·3]</c>, in the unit cube <c>[0, 1]</c>.</param>
    /// <param name="resolution">Cells per axis.</param>
    /// <param name="truncatedTriangles">Triangles that spanned more grid lines than <see cref="GridCrossings.MaxLatticeSpan"/> and lost surface; zero for a mesh that was subdivided first.</param>
    public GridCrossingRecords(long[] keys, sbyte[] flagAxis, float[] points, int resolution, int truncatedTriangles)
    {
        Keys = keys;
        FlagAxis = flagAxis;
        Points = points;
        Resolution = resolution;
        TruncatedTriangles = truncatedTriangles;
    }

    /// <summary>Linear cell index of each record.</summary>
    public long[] Keys { get; }

    /// <summary>The edge axis flagged on each record's cell, or -1.</summary>
    public sbyte[] FlagAxis { get; }

    /// <summary>Crossing positions, <c>[N·3]</c>.</summary>
    public float[] Points { get; }

    /// <summary>Cells per axis.</summary>
    public int Resolution { get; }

    /// <summary>Triangles that lost surface to the span bound.</summary>
    public int TruncatedTriangles { get; }

    /// <summary>The number of records.</summary>
    public int Count => Keys.Length;
}
