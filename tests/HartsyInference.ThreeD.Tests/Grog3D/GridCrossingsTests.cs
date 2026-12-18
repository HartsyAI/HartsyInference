using HartsyInference.ThreeD.Geometry.Ops;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The grid-edge crossings of a mesh, their reduction to cells, and the quad rule for the edge flags.</summary>
[Trait("Category", "Unit")]
public sealed class GridCrossingsTests
{
    // A flat triangle at z = 0.05 (0.55 in the shifted cube): on a 4^3 lattice the lines along z that pass through it are (x, y) in {(.25,.25), (.25,.5), (.5,.25)}.
    private static readonly float[] Vertices = [-0.4f, -0.4f, 0.05f, 0.3f, -0.4f, 0.05f, -0.4f, 0.3f, 0.05f];
    private static readonly int[] Faces = [0, 1, 2];

    [Fact]
    public void AFlatTriangle_CrossesTheLinesThroughIt_AndMarksFourCellsEach()
    {
        GridCrossingRecords records = GridCrossings.Find(Vertices, Faces, 4);

        Assert.Equal(12, records.Count);
        Assert.Equal(0, records.TruncatedTriangles);
        Assert.All(records.Keys, key => Assert.Equal(2, key % 4));
        Assert.All(Enumerable.Range(0, records.Count), i => Assert.Equal(0.55f, records.Points[i * 3 + 2], 5));
        HashSet<long> flagged = [];
        for (int i = 0; i < records.Count; i++)
        {
            if (records.FlagAxis[i] >= 0)
            {
                Assert.Equal(2, records.FlagAxis[i]);
                flagged.Add(records.Keys[i]);
            }
        }

        // The flag sits on the lower corner of the four cells around each crossing: cells (0,0), (0,1) and (1,0) of the plane z = 2.
        Assert.Equal(new HashSet<long> { Cell(0, 0, 2), Cell(0, 1, 2), Cell(1, 0, 2) }, flagged);
    }

    [Fact]
    public void ARecordWhoseCellLiesOutsideTheGrid_IsDroppedByTheReduction()
    {
        // Key -1 marks a cell off the grid; the two records of cell 5 = (0, 1, 1) at resolution 4 average to one row and carry the one flag.
        float[] points = [0.1f, 0.2f, 0.3f, 0.3f, 0.4f, 0.5f, 0.5f, 0.6f, 0.7f];
        GridCrossingRecords records = new([-1, 5, 5], [-1, 2, -1], points, 4, 0);

        CrossingCells cells = GridCrossingReducer.Reduce(records);

        Assert.Equal(1, cells.Count);
        Assert.Equal([0, 1, 1], cells.Coords);
        Assert.Equal([2], cells.Counts);
        Assert.Equal([0.4f, 0.5f, 0.6f], cells.MeanPoints);
        Assert.Equal([false, false, true], cells.Intersected);
    }

    [Fact]
    public void TheReduction_GivesOneRowPerCell_InLatticeOrder_WithMeanPointAndFlags()
    {
        CrossingCells cells = GridCrossingReducer.Reduce(GridCrossings.Find(Vertices, Faces, 4));

        Assert.Equal(8, cells.Count);
        long previous = -1;
        for (int i = 0; i < cells.Count; i++)
        {
            long key = Cell(cells.Coords[i * 3], cells.Coords[i * 3 + 1], cells.Coords[i * 3 + 2]);
            Assert.True(key > previous);
            previous = key;
            Assert.Equal(0.55f, cells.MeanPoints[i * 3 + 2], 5);
        }

        // The cell (1, 1, 2) lies around all three crossings.
        int shared = Enumerable.Range(0, cells.Count).Single(i => cells.Coords[i * 3] == 1 && cells.Coords[i * 3 + 1] == 1);
        Assert.Equal(3, cells.Counts[shared]);
        Assert.Equal(3, cells.Intersected.Count(f => f));
        Assert.All(Enumerable.Range(0, cells.Count), i => Assert.False(cells.Intersected[i * 3] || cells.Intersected[i * 3 + 1]));
    }

    [Fact]
    public void ATriangleLongerThanTheSpanBound_IsCounted_NotSilentlyDropped()
    {
        float[] vertices = [-0.45f, -0.45f, 0f, 0.45f, -0.45f, 0f, -0.45f, 0.45f, 0f];

        GridCrossingRecords records = GridCrossings.Find(vertices, Faces, 64);

        Assert.Equal(1, records.TruncatedTriangles);
    }

    [Fact]
    public void AFlagStands_OnlyWhenTheOtherThreeCellsOfItsQuadExist()
    {
        // Cell (0,0,0) flags axis 0, whose quad is (0,0,0), (0,1,0), (0,0,1), (0,1,1); cells are in lattice order.
        int[] coords = [0, 0, 0, 0, 0, 1, 0, 1, 0];
        bool[] flags = [true, false, false, false, false, false, false, false, false];
        CrossingCells missing = new(coords, new float[9], flags, [1, 1, 1], 4);
        CrossingCells whole = new([0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1], new float[12], [.. flags, false, false, false], [1, 1, 1, 1], 4);

        Assert.False(QuadFeasibility.Filter(missing)[0]);
        Assert.True(QuadFeasibility.Filter(whole)[0]);
    }

    [Fact]
    public void TheCrossings_AreTheSameWhenRunTwice()
    {
        float[] vertices = [-0.4f, -0.4f, 0.05f, 0.4f, -0.4f, 0.1f, 0f, 0.4f, -0.05f, 0.3f, 0.3f, 0.3f];
        int[] faces = [0, 1, 2, 1, 3, 2];

        GridCrossingRecords a = GridCrossings.Find(vertices, faces, 32);
        GridCrossingRecords b = GridCrossings.Find(vertices, faces, 32);

        Assert.Equal(a.Keys, b.Keys);
        Assert.Equal(a.Points, b.Points);
        Assert.Equal(a.FlagAxis, b.FlagAxis);
    }

    private static long Cell(int x, int y, int z) => ((long)x * 4 + y) * 4 + z;
}
