using HartsyInference.Core.Exceptions;

namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// Welds vertices that fall on the same cell of a fine quantisation grid, then drops degenerate and repeated triangles (the release's <c>weld_mesh</c>). Welded vertices
/// are the mean of their group and come out in lexicographic order of their quantised position; the surviving triangles come out in lexicographic order of their sorted
/// vertex triple, each the first of its kind in the input.
/// </summary>
public static class QuantizedVertexWeld
{
    /// <summary>Welds <paramref name="vertices"/> quantised to <paramref name="tolerance"/>.</summary>
    /// <param name="vertices">Vertex positions <c>[V·3]</c>.</param>
    /// <param name="faces">Triangle vertex indices <c>[F·3]</c>.</param>
    /// <param name="tolerance">The quantisation step.</param>
    /// <exception cref="HartsyInferenceException">Every triangle collapses.</exception>
    public static (float[] Vertices, int[] Faces) Weld(float[] vertices, int[] faces, float tolerance)
    {
        ArgumentNullException.ThrowIfNull(vertices);
        ArgumentNullException.ThrowIfNull(faces);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(tolerance, 0f);
        int vertexCount = vertices.Length / 3;
        (long X, long Y, long Z)[] quantized = new (long, long, long)[vertexCount];
        for (int i = 0; i < vertexCount; i++)
        {
            quantized[i] = (Quantize(vertices[i * 3], tolerance), Quantize(vertices[i * 3 + 1], tolerance), Quantize(vertices[i * 3 + 2], tolerance));
        }

        int[] byPosition = new int[vertexCount];
        for (int i = 0; i < vertexCount; i++)
        {
            byPosition[i] = i;
        }

        Array.Sort(byPosition, (a, b) =>
        {
            int c = quantized[a].X.CompareTo(quantized[b].X);
            if (c == 0)
            {
                c = quantized[a].Y.CompareTo(quantized[b].Y);
            }

            if (c == 0)
            {
                c = quantized[a].Z.CompareTo(quantized[b].Z);
            }

            return c == 0 ? a.CompareTo(b) : c;
        });

        int[] inverse = new int[vertexCount];
        List<float> welded = new();
        List<int> members = new();
        int unique = -1;
        for (int i = 0; i < vertexCount; i++)
        {
            int v = byPosition[i];
            if (i == 0 || quantized[v] != quantized[byPosition[i - 1]])
            {
                if (unique >= 0)
                {
                    Finish(welded, members[unique]);
                }

                unique++;
                members.Add(0);
                welded.Add(0f);
                welded.Add(0f);
                welded.Add(0f);
            }

            inverse[v] = unique;
            members[unique]++;
            welded[unique * 3] += vertices[v * 3];
            welded[unique * 3 + 1] += vertices[v * 3 + 1];
            welded[unique * 3 + 2] += vertices[v * 3 + 2];
        }

        if (unique >= 0)
        {
            Finish(welded, members[unique]);
        }

        // Remap, drop collapsed triangles, then keep the first of each repeated vertex triple.
        List<(int A, int B, int C, int Row)> candidates = new();
        for (int t = 0; t < faces.Length / 3; t++)
        {
            int a = inverse[faces[t * 3]];
            int b = inverse[faces[t * 3 + 1]];
            int c = inverse[faces[t * 3 + 2]];
            if (a == b || b == c || c == a)
            {
                continue;
            }

            candidates.Add((a, b, c, t));
        }

        if (candidates.Count == 0)
        {
            throw new HartsyInferenceException("Welding removed every triangle.");
        }

        (int A, int B, int C, int Row)[] sorted = candidates.ToArray();
        Array.Sort(sorted, (x, y) =>
        {
            Sort3(x.A, x.B, x.C, out int xa, out int xb, out int xc);
            Sort3(y.A, y.B, y.C, out int ya, out int yb, out int yc);
            int c = xa.CompareTo(ya);
            if (c == 0)
            {
                c = xb.CompareTo(yb);
            }

            if (c == 0)
            {
                c = xc.CompareTo(yc);
            }

            return c == 0 ? x.Row.CompareTo(y.Row) : c;
        });

        List<int> outFaces = new(sorted.Length * 3);
        for (int i = 0; i < sorted.Length; i++)
        {
            if (i > 0 && SameTriple(sorted[i], sorted[i - 1]))
            {
                continue;
            }

            outFaces.Add(sorted[i].A);
            outFaces.Add(sorted[i].B);
            outFaces.Add(sorted[i].C);
        }

        return (welded.ToArray(), outFaces.ToArray());
    }

    // Python rounds half to even; so does Math.Round's default.
    private static long Quantize(float value, float tolerance) => (long)MathF.Round(value / tolerance, MidpointRounding.ToEven);

    private static void Finish(List<float> welded, int members)
    {
        int at = welded.Count - 3;
        float count = members;
        welded[at] /= count;
        welded[at + 1] /= count;
        welded[at + 2] /= count;
    }

    private static void Sort3(int a, int b, int c, out int lo, out int mid, out int hi)
    {
        lo = Math.Min(a, Math.Min(b, c));
        hi = Math.Max(a, Math.Max(b, c));
        mid = a + b + c - lo - hi;
    }

    private static bool SameTriple((int A, int B, int C, int Row) x, (int A, int B, int C, int Row) y)
    {
        Sort3(x.A, x.B, x.C, out int xa, out int xb, out int xc);
        Sort3(y.A, y.B, y.C, out int ya, out int yb, out int yc);
        return xa == ya && xb == yb && xc == yc;
    }
}
