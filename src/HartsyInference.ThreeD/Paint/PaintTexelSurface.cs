using HartsyInference.ThreeD.Geometry.Ops;

namespace HartsyInference.ThreeD.Paint;

/// <summary>The 3D position, in the render frame, of every UV-covered texel of a mesh (<c>MeshRender.extract_textiles</c>): the points the
/// bake looks up in each view.</summary>
public sealed class PaintTexelSurface
{
    private readonly int[]? _triangles, _indices;
    private readonly float[]? _normals, _vertices;

    private PaintTexelSurface(int width, int height, int[] texels, float[] positions, int[]? triangles = null, PaintMeshFrame? frame = null)
    {
        _triangles = triangles;
        _indices = frame?.Indices;
        _vertices = frame?.Vertices;
        _normals = frame is null ? null : PaintViewRenderer.FaceNormals(frame);
        Width = width;
        Height = height;
        Texels = texels;
        Positions = positions;
    }

    /// <summary>Texture width.</summary>
    public int Width { get; }

    /// <summary>Texture height.</summary>
    public int Height { get; }

    /// <summary>Linear index (<c>y * Width + x</c>) of each covered texel.</summary>
    public int[] Texels { get; }

    /// <summary>Position per covered texel, three floats each, same order as <see cref="Texels"/>.</summary>
    public float[] Positions { get; }

    /// <summary>Number of covered texels.</summary>
    public int Count => Texels.Length;

    /// <summary>Matches a one-based camera face to the texel's triangle. Rounding can cross a continuous edge but not a separate layer.</summary>
    internal bool TryVisibleTriangle(int index, int faceId, out int triangle)
    {
        int visible = faceId - 1;
        triangle = _triangles is null ? visible : _triangles[index];
        if (visible < 0)
            return false;
        if (triangle == visible)
            return true;

        int a = triangle * 3, b = visible * 3;
        ReadOnlySpan<int> adjacent = _indices.AsSpan(b, 3);
        int shared = 0;
        for (int k = 0; k < 3; k++)
            if (adjacent.Contains(_indices![a + k]))
                shared++;
        if (shared < 2 && !SharesSplitEdge(a, b))
            return false;
        // Reject folds even when the two faces nearly touch in depth (within about 18 degrees is continuous).
        float[] n = _normals!;
        return n[a] * n[b] + n[a + 1] * n[b + 1] + n[a + 2] * n[b + 2] >= 0.95f;
    }

    // UV chart splits duplicate vertex indices. Require both exact endpoints in reverse order.
    private bool SharesSplitEdge(int a, int b)
    {
        bool SamePoint(int i, int j)
        {
            int p = _indices![i] * 3, q = _indices[j] * 3;
            float[] v = _vertices!;
            return v[p] == v[q] && v[p + 1] == v[q + 1] && v[p + 2] == v[q + 2];
        }

        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                if (SamePoint(a + i, b + j) && SamePoint(a + (i + 1) % 3, b + (j + 2) % 3))
                    return true;
        return false;
    }

    /// <summary>A thin foreground edge can miss the nearest raster sample. Check the other pixel owners
    /// around the projected point at its exact coordinates. Paint views are orthographic.</summary>
    internal bool Occluded(int triangle, int[] faces, int side, int px, int py, float[] camera, double x, double y, double z)
    {
        if (_indices is null || side <= 2)
            return false;
        int left = Math.Clamp(px - 1, 0, side - 3), top = Math.Clamp(py - 1, 0, side - 3);
        int first = top * side + left;
        int previous = -1;
        for (int row = first; row <= first + 2 * side; row += side)
        {
            for (int pixel = row; pixel <= row + 2; pixel++)
            {
                int other = faces[pixel] - 1;
                if (other < 0 || other == triangle || other == previous)
                    continue;
                previous = other;
                int a = _indices[other * 3] * 3, b = _indices[other * 3 + 1] * 3, c = _indices[other * 3 + 2] * 3;
                double ax = camera[a], ay = camera[a + 1], az = camera[a + 2];
                double bx = camera[b] - ax, by = camera[b + 1] - ay, cx = camera[c] - ax, cy = camera[c + 1] - ay;
                double area = bx * cy - by * cx;
                if (Math.Abs(area) < 1e-15)
                    continue;
                double u = ((x - ax) * cy - (y - ay) * cx) / area;
                double v = ((y - ay) * bx - (x - ax) * by) / area;
                // Allow for float roundoff on shared edges in the normalized camera frame.
                if (u >= 0 && v >= 0 && u + v <= 1 && az + u * (camera[b + 2] - az) + v * (camera[c + 2] - az) > z + 1e-5)
                    return true;
            }
        }
        return false;
    }

    /// <summary>A surface from texels and positions that are already known (a reference dump); <paramref name="texels"/> are linear indices <c>y * width + x</c> and <paramref name="positions"/> three floats each.</summary>
    internal static PaintTexelSurface FromTexels(int width, int height, int[] texels, float[] positions)
    {
        ArgumentNullException.ThrowIfNull(texels);
        ArgumentNullException.ThrowIfNull(positions);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), "The texture needs a positive size.");
        if (positions.Length != texels.Length * 3 || texels.Any(t => t < 0 || t >= (long)width * height) || texels.Distinct().Count() != texels.Length)
            throw new ArgumentException("The texels must be distinct, lie in the texture and have one position each.");
        return new PaintTexelSurface(width, height, texels, positions);
    }

    /// <summary>Rasterizes the frame's triangles in UV space (one UV pair per vertex of <paramref name="uvs"/>) and interpolates positions.</summary>
    public static PaintTexelSurface Create(PaintMeshFrame frame, ReadOnlySpan<float> uvs, int width, int height, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        if (uvs.Length != frame.Vertices.Length / 3 * 2)
            throw new ArgumentException("The mesh needs one UV per vertex.", nameof(uvs));
        RasterizedUvMap map = Rasterizer.Rasterize(uvs, frame.Indices, width, height, cancellationToken);
        int count = 0;
        foreach (int id in map.TriangleIds)
            if (id >= 0)
                count++;
        int[] texels = new int[count];
        float[] positions = new float[count * 3];
        int n = 0;
        for (int texel = 0; texel < map.TriangleIds.Length; texel++)
        {
            int tri = map.TriangleIds[texel];
            if (tri < 0)
                continue;
            float b1 = map.Barycentric[texel * 2], b2 = map.Barycentric[texel * 2 + 1], b0 = 1f - b1 - b2;
            int a = frame.Indices[tri * 3] * 3, b = frame.Indices[tri * 3 + 1] * 3, c = frame.Indices[tri * 3 + 2] * 3;
            texels[n] = texel;
            // Compact in place as n never exceeds texel. Reference dumps lack this ownership information.
            map.TriangleIds[n] = tri;
            for (int k = 0; k < 3; k++)
                positions[n * 3 + k] = b0 * frame.Vertices[a + k] + b1 * frame.Vertices[b + k] + b2 * frame.Vertices[c + k];
            n++;
        }
        return new PaintTexelSurface(width, height, texels, positions, map.TriangleIds, frame);
    }
}
