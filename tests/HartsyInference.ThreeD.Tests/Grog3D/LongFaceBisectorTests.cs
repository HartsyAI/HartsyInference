using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Geometry.Ops;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>Subdivision of triangles too long for the crossing search.</summary>
[Trait("Category", "Unit")]
public sealed class LongFaceBisectorTests
{
    [Fact]
    public void AShortTriangle_IsReturnedUntouched()
    {
        float[] vertices = [0f, 0f, 0f, 0.004f, 0f, 0f, 0f, 0.004f, 0f];
        int[] faces = [0, 1, 2];

        (float[] v, int[] f) = LongFaceBisector.Bisect(vertices, faces, 512);

        Assert.Same(vertices, v);
        Assert.Same(faces, f);
    }

    [Fact]
    public void ALongTriangle_IsSplit_UntilNoSpanPassesThree_AndKeepsItsArea()
    {
        float[] vertices = [-0.2f, -0.2f, 0f, 0.2f, -0.1f, 0f, -0.1f, 0.2f, 0.05f];
        int[] faces = [0, 1, 2];

        (float[] v, int[] f) = LongFaceBisector.Bisect(vertices, faces, 512);

        Assert.True(f.Length / 3 > 8);
        for (int t = 0; t < f.Length / 3; t++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                float[] c = [v[f[t * 3] * 3 + axis], v[f[t * 3 + 1] * 3 + axis], v[f[t * 3 + 2] * 3 + axis]];
                Assert.True((c.Max() - c.Min()) * 512 <= 3f + 1e-3f);
            }
        }

        Assert.Equal(Area(vertices, faces), Area(v, f), 5);
    }

    [Fact]
    public void TheFirstHalvesFollowTheKeptFaces_ThenTheSecondHalves_WithTheMidpointsAfterTheOldVertices()
    {
        // One long triangle beside one short: after one pass the short stays first, then the two children of the long one.
        float[] vertices = [0f, 0f, 0f, 0.0025f, 0f, 0f, 0f, 0.0025f, 0f, 0f, 0f, 0.1f, 0.008f, 0f, 0.1f, 0.004f, 0.002f, 0.1f];
        int[] faces = [0, 1, 2, 3, 4, 5];

        (float[] v, int[] f) = LongFaceBisector.Bisect(vertices, faces, 512, maxSpanVoxels: 3, maxPasses: 1);

        Assert.Equal(7 * 3, v.Length);
        Assert.Equal([0, 1, 2], f[..3]);
        // The long edge of the second triangle is 3-4: its midpoint is vertex 6, and the first half (3, 6, 5) follows the kept face.
        Assert.Equal([3, 6, 5], f[3..6]);
        Assert.Equal([6, 4, 5], f[6..9]);
    }

    [Fact]
    public void ATriangleThatCannotBeSplitEnough_IsRefused()
    {
        float[] vertices = [-0.5f, -0.5f, 0f, 0.5f, -0.5f, 0f, -0.5f, 0.5f, 0f];

        Assert.Throws<HartsyInferenceException>(() => LongFaceBisector.Bisect(vertices, [0, 1, 2], 512, maxPasses: 2));
    }

    private static double Area(float[] v, int[] f)
    {
        double total = 0;
        for (int t = 0; t < f.Length / 3; t++)
        {
            double[] a = P(v, f[t * 3]), b = P(v, f[t * 3 + 1]), c = P(v, f[t * 3 + 2]);
            double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], wx = c[0] - a[0], wy = c[1] - a[1], wz = c[2] - a[2];
            double cx = uy * wz - uz * wy, cy = uz * wx - ux * wz, cz = ux * wy - uy * wx;
            total += 0.5 * Math.Sqrt(cx * cx + cy * cy + cz * cz);
        }

        return total;
    }

    private static double[] P(float[] v, int i) => [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]];
}
