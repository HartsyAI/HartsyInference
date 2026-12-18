using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Geometry.Ops;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>Vertex welding with the release's ordering.</summary>
[Trait("Category", "Unit")]
public sealed class QuantizedVertexWeldTests
{
    [Fact]
    public void CoincidentVertices_Merge_RepeatedAndDegenerateTrianglesGo_AndTheOrderIsLexicographic()
    {
        // Vertices 0 and 4 coincide; faces 0 and 1 then repeat one triangle; face 3 is degenerate.
        float[] vertices = [0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f, 1f, 1f, 0f, 0f, 0f, 0f];
        int[] faces = [0, 1, 2, 4, 1, 2, 1, 3, 2, 0, 0, 1];

        (float[] v, int[] f) = QuantizedVertexWeld.Weld(vertices, faces, 1e-5f);

        Assert.Equal(4 * 3, v.Length);
        // Sorted by x, then y, then z: (0,0,0), (0,1,0), (1,0,0), (1,1,0).
        Assert.Equal([0f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 0f, 1f, 1f, 0f], v);
        Assert.Equal(2 * 3, f.Length);
        // Triangles come sorted by their sorted vertex triple: {0,1,2} then {1,2,3}; each keeps the winding of its first occurrence.
        Assert.Equal([0, 2, 1, 2, 3, 1], f);
    }

    [Fact]
    public void VerticesCloserThanTheTolerance_AreAveraged()
    {
        float[] vertices = [0f, 0f, 0f, 2e-6f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f];

        (float[] v, _) = QuantizedVertexWeld.Weld(vertices, [0, 2, 3, 1, 2, 3], 1e-5f);

        Assert.Equal(3 * 3, v.Length);
        Assert.Equal(1e-6f, v[0], 8);
    }

    [Fact]
    public void WhenEveryTriangleCollapses_TheWeldIsRefused()
    {
        float[] vertices = [0f, 0f, 0f, 1e-7f, 0f, 0f, 0f, 1e-7f, 0f];

        Assert.Throws<HartsyInferenceException>(() => QuantizedVertexWeld.Weld(vertices, [0, 1, 2], 1e-5f));
    }
}
