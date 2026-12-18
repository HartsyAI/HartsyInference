using HartsyInference.Core.Exceptions;

namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// Bisects every triangle that spans more than <c>maxSpanVoxels</c> voxels on an axis across its longest edge, repeatedly, so that <see cref="GridCrossings"/> loses
/// no surface (the release's <c>subdivide_for_grid_crossings</c>). Children are appended after the untouched faces, the first halves of all split faces and then
/// the second halves; the new midpoint vertices follow the old vertices.
/// </summary>
public static class LongFaceBisector
{
    /// <summary>The largest face count a subdivision may reach.</summary>
    public const int MaxFaces = 20_000_000;

    /// <summary>Subdivides until no triangle spans more than <paramref name="maxSpanVoxels"/> voxels on an axis.</summary>
    /// <param name="vertices">Vertex positions <c>[V·3]</c> in the unit cube.</param>
    /// <param name="faces">Triangle vertex indices <c>[F·3]</c>.</param>
    /// <param name="resolution">Voxels per axis of the unit cube.</param>
    /// <param name="maxSpanVoxels">The span a triangle may keep.</param>
    /// <param name="maxPasses">The most bisection passes.</param>
    /// <exception cref="HartsyInferenceException">The face count passes <see cref="MaxFaces"/>, or a triangle is still too long after the last pass.</exception>
    public static (float[] Vertices, int[] Faces) Bisect(float[] vertices, int[] faces, int resolution, int maxSpanVoxels = 3, int maxPasses = 16)
    {
        ArgumentNullException.ThrowIfNull(vertices);
        ArgumentNullException.ThrowIfNull(faces);
        float[] v = vertices;
        int[] f = faces;
        for (int pass = 0; pass <= maxPasses; pass++)
        {
            bool[] split = new bool[f.Length / 3];
            int splitCount = 0;
            for (int t = 0; t < split.Length; t++)
            {
                if (Span(v, f, t, resolution) > maxSpanVoxels)
                {
                    split[t] = true;
                    splitCount++;
                }
            }

            if (splitCount == 0)
            {
                return (v, f);
            }

            if (pass == maxPasses)
            {
                break;
            }

            (v, f) = Pass(v, f, split, splitCount);
            if (f.Length / 3 > MaxFaces)
            {
                throw new HartsyInferenceException($"Subdivision for grid crossings passed {MaxFaces:N0} faces; reduce the mesh.");
            }
        }

        throw new HartsyInferenceException($"Triangles still span more than {maxSpanVoxels} voxels after {maxPasses} bisection passes.");
    }

    private static float Span(float[] v, int[] f, int t, int resolution)
    {
        float widest = 0f;
        for (int axis = 0; axis < 3; axis++)
        {
            float a = v[f[t * 3] * 3 + axis];
            float b = v[f[t * 3 + 1] * 3 + axis];
            float c = v[f[t * 3 + 2] * 3 + axis];
            float span = (MathF.Max(a, MathF.Max(b, c)) - MathF.Min(a, MathF.Min(b, c))) * resolution;
            widest = MathF.Max(widest, span);
        }

        return widest;
    }

    private static (float[] Vertices, int[] Faces) Pass(float[] v, int[] f, bool[] split, int splitCount)
    {
        int faceCount = f.Length / 3;
        int vertexCount = v.Length / 3;
        float[] vertices = new float[(vertexCount + splitCount) * 3];
        Array.Copy(v, vertices, v.Length);
        int[] faces = new int[(faceCount + splitCount) * 3];
        int kept = faceCount - splitCount;
        int k = 0;
        int s = 0;
        Span<float> length = stackalloc float[3];
        for (int t = 0; t < faceCount; t++)
        {
            if (!split[t])
            {
                Array.Copy(f, t * 3, faces, k * 3, 3);
                k++;
                continue;
            }

            Span<int> tri = f.AsSpan(t * 3, 3);
            for (int e = 0; e < 3; e++)
            {
                int p = tri[e] * 3;
                int q = tri[(e + 1) % 3] * 3;
                float dx = v[q] - v[p];
                float dy = v[q + 1] - v[p + 1];
                float dz = v[q + 2] - v[p + 2];
                length[e] = dx * dx + dy * dy + dz * dz;
            }

            // The first longest edge wins a tie.
            int edge = length[1] > length[0] ? 1 : 0;
            if (length[2] > length[edge])
            {
                edge = 2;
            }

            int ia = tri[edge];
            int ib = tri[(edge + 1) % 3];
            int other = tri[(edge + 2) % 3];
            int mid = vertexCount + s;
            for (int d = 0; d < 3; d++)
            {
                vertices[mid * 3 + d] = (v[ia * 3 + d] + v[ib * 3 + d]) * 0.5f;
            }

            // First halves land after the kept faces in split order; second halves follow all first halves.
            int first = (kept + s) * 3;
            int second = (kept + splitCount + s) * 3;
            (faces[first], faces[first + 1], faces[first + 2]) = (ia, mid, other);
            (faces[second], faces[second + 1], faces[second + 2]) = (mid, ib, other);
            s++;
        }

        return (vertices, faces);
    }
}
