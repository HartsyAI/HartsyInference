using System.Numerics;
using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Geometry.Ops;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>A mesh to the packed O-Voxel grid, in its own prep cube.</summary>
[Trait("Category", "Unit")]
public sealed class OVoxelBuilderTests
{
    // A closed box with corners (lo, hi), outward windings not needed: the crossings ignore orientation.
    private static (float[] Vertices, int[] Faces) Box(Vector3 lo, Vector3 hi)
    {
        List<float> verts = [];
        for (int i = 0; i < 8; i++)
        {
            verts.Add((i & 1) == 0 ? lo.X : hi.X);
            verts.Add((i & 2) == 0 ? lo.Y : hi.Y);
            verts.Add((i & 4) == 0 ? lo.Z : hi.Z);
        }

        int[] faces =
        [
            0, 1, 3, 0, 3, 2, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 3, 7, 1, 7, 5,
        ];
        return (verts.ToArray(), faces);
    }

    [Fact]
    public void ABox_FitsTheCube_WithTwoPercentPaddingAside_AndFlagsItsEdges()
    {
        (float[] v, int[] f) = Box(new Vector3(1f, 2f, 3f), new Vector3(1.5f, 2.5f, 3.5f));

        OVoxelGrid grid = OVoxelBuilder.Build(v, f, resolution: 32);

        Assert.Equal(0.5f * 1.04f, grid.Side, 5);
        Assert.Equal(1.25f - grid.Side / 2, grid.Origin.X, 5);
        Assert.Equal(32, grid.Resolution);
        Assert.True(grid.Count > 100);
        Assert.Equal(grid.Count * 3, grid.Local.Length);
        Assert.Contains(true, grid.Intersected);
        Assert.All(grid.Coords, c => Assert.InRange(c, 0, 31));
        long previous = -1;
        for (int i = 0; i < grid.Count; i++)
        {
            long key = ((long)grid.Coords[i * 3] * 32 + grid.Coords[i * 3 + 1]) * 32 + grid.Coords[i * 3 + 2];
            Assert.True(key > previous);
            previous = key;
        }
    }

    [Fact]
    public void ScalingTheMeshByAPowerOfTwo_GivesTheSameGrid_AndMovingItChangesNoCell()
    {
        (float[] v, int[] f) = Box(new Vector3(1f, 2f, 3f), new Vector3(1.5f, 2.4f, 3.3f));
        float[] scaled = v.Select(x => x * 4f).ToArray();
        float[] moved = v.Select((x, i) => x + (i % 3 == 0 ? 8f : i % 3 == 1 ? -16f : 2f)).ToArray();

        OVoxelGrid a = OVoxelBuilder.Build(v, f, 32);
        OVoxelGrid b = OVoxelBuilder.Build(scaled, f, 32);
        OVoxelGrid c = OVoxelBuilder.Build(moved, f, 32);

        Assert.Equal(a.Coords, b.Coords);
        Assert.Equal(a.Local, b.Local);
        Assert.Equal(a.Intersected, b.Intersected);
        Assert.Equal(a.Side * 4f, b.Side, 5);
        // A translation rounds differently in float. The origin error is about 1e-6 of a side, which is far below a voxel, so the occupied
        // cells agree. The offset bytes are not asserted: the grid walk accepts a lattice node on a triangle edge when its barycentric weight is
        // exactly zero or more, with no tolerance (as upstream's comparisons do), so a translation can count or drop such a node and change a
        // cell's mean point. Checked on three boxes: cell coordinates equal in all three, offset bytes differing by up to 128.
        Assert.Equal(a.Coords, c.Coords);
    }

    [Fact]
    public void TheOffsets_AreTheBytesOver255_AndStayInsideTheCell()
    {
        (float[] v, int[] f) = Box(Vector3.Zero, Vector3.One);

        OVoxelGrid grid = OVoxelBuilder.Build(v, f, 16);
        float[] offsets = grid.Offsets();

        for (int i = 0; i < offsets.Length; i++)
        {
            Assert.Equal(grid.Local[i] / 255f, offsets[i]);
            Assert.InRange(offsets[i], 0f, 1f);
        }
    }

    [Fact]
    public void AMeshWithNoTriangles_AndAnIndexOutsideTheVertices_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => OVoxelBuilder.Build([0f, 0f, 0f], [], 16));
        Assert.Throws<ArgumentException>(() => OVoxelBuilder.Build([0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f], [0, 1, 3], 16));
    }

    [Fact]
    public void WhenWeldingCollapsesEveryTriangle_TheBuildIsRefused()
    {
        Assert.Throws<HartsyInferenceException>(() => OVoxelBuilder.Build([0f, 0f, 0f, 0f, 0f, 0f, 1f, 0f, 0f], [0, 1, 2], 16));
    }

    [Fact]
    public void ACancelledToken_StopsTheBuild()
    {
        (float[] v, int[] f) = Box(Vector3.Zero, Vector3.One);
        using CancellationTokenSource cts = new();
        cts.Cancel();

        Assert.Throws<OperationCanceledException>(() => OVoxelBuilder.Build(v, f, 16, cancellationToken: cts.Token));
    }
}
