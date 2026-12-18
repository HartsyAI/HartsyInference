using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The Grog3D mesh repair on the engine's toolkit, checked by what it must leave: a closed manifold surface inside the cube at about the target size. CuMesh (what upstream runs) cannot be
/// built here, so there is no triangle-for-triangle reference.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DMeshRepairTests(ITestOutputHelper output)
{
    /// <summary>A latitude-longitude sphere of radius <paramref name="radius"/> with <paramref name="skip"/> triangles left out near the equator (a hole).</summary>
    private static Mesh Sphere(float radius, int rings, int segments, int skip)
    {
        List<float> vertices = [0, radius, 0];
        for (int r = 1; r < rings; r++)
        {
            double phi = Math.PI * r / rings;
            for (int s = 0; s < segments; s++)
            {
                double theta = 2 * Math.PI * s / segments;
                vertices.AddRange([(float)(radius * Math.Sin(phi) * Math.Cos(theta)), (float)(radius * Math.Cos(phi)), (float)(radius * Math.Sin(phi) * Math.Sin(theta))]);
            }
        }

        vertices.AddRange([0, -radius, 0]);
        int bottom = (rings - 1) * segments + 1;
        List<int> faces = [];
        for (int s = 0; s < segments; s++)
        {
            faces.AddRange([0, 1 + s, 1 + (s + 1) % segments]);
        }

        for (int r = 0; r < rings - 2; r++)
        {
            for (int s = 0; s < segments; s++)
            {
                int a = 1 + r * segments + s, b = 1 + r * segments + (s + 1) % segments, c = a + segments, d = b + segments;
                faces.AddRange([a, c, b, b, c, d]);
            }
        }

        for (int s = 0; s < segments; s++)
        {
            faces.AddRange([bottom, 1 + (rings - 2) * segments + (s + 1) % segments, 1 + (rings - 2) * segments + s]);
        }

        int equator = faces.Count / 2 / 3 * 3;
        faces.RemoveRange(equator, skip * 3);
        return new Mesh { Vertices = [.. vertices], Indices = [.. faces] };
    }

    [Theory]
    [InlineData(512, 512)]
    [InlineData(100, 100)]
    [InlineData(1000, 1024)]
    [InlineData(33, 34)]
    [InlineData(2048, 2048)]
    [InlineData(20, 20)]
    public void TheRemeshGrid_HalvesEvenlyDownToAtMost32(int requested, int expected)
    {
        Assert.Equal(expected, Grog3DMeshRepair.RemeshResolution(requested));
        Assert.Throws<ArgumentOutOfRangeException>(() => Grog3DMeshRepair.RemeshResolution(0));
    }

    [Fact]
    public void ASphereWithAHole_ComesBackClosedAndManifold_InsideTheCube_AtAboutTheTarget()
    {
        Mesh holed = Sphere(0.3f, 24, 36, skip: 6);
        MeshStats before = MeshStatistics.Measure(holed);
        Assert.False(before.Watertight);

        Mesh repaired = Grog3DMeshRepair.Repair(holed, resolution: 64, targetFaces: 600);

        MeshStats after = MeshStatistics.Measure(repaired);
        output.WriteLine($"{before.TriangleCount} faces ({before.BoundaryEdges} boundary edges) -> {after.TriangleCount} faces, boundary {after.BoundaryEdges}, components {after.Components}, box {string.Join(",", after.Min)} .. {string.Join(",", after.Max)}");
        Assert.True(after.Watertight);
        Assert.Equal(0, after.NonManifoldEdges);
        Assert.Equal(2, after.Components); // the outer and the inner sheet of the narrow band, as upstream's remesh leaves them
        Assert.InRange(after.TriangleCount, 200, 660);
        Assert.All(after.Min, v => Assert.InRange(v, -0.5f, -0.2f));
        Assert.All(after.Max, v => Assert.InRange(v, 0.2f, 0.5f));
        Assert.NotNull(repaired.Normals);
    }

    [Fact]
    public void WithOuterShellOnly_TheInnerSheetIsDropped()
    {
        Mesh repaired = Grog3DMeshRepair.Repair(Sphere(0.3f, 24, 36, skip: 6), resolution: 64, targetFaces: 600, outerShellOnly: true);

        MeshStats stats = MeshStatistics.Measure(repaired);
        output.WriteLine($"{stats.TriangleCount} faces, components {stats.Components}, watertight {stats.Watertight}");
        Assert.True(stats.Watertight);
        Assert.Equal(1, stats.Components);
    }

    [Fact]
    public void AnEmptyMesh_AndABadTarget_AreRefused_AndACancelledTokenStopsIt()
    {
        Mesh empty = new() { Vertices = [], Indices = [] };
        Mesh sphere = Sphere(0.3f, 12, 18, skip: 0);

        Assert.Throws<ArgumentException>(() => Grog3DMeshRepair.Repair(empty, 64, 100));
        Assert.Throws<ArgumentOutOfRangeException>(() => Grog3DMeshRepair.Repair(sphere, 64, 0));
        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => Grog3DMeshRepair.Repair(sphere, 64, 100, cancellationToken: cancelled.Token));
    }
}
