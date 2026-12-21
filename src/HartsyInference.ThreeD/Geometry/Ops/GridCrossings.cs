namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// The grid edges a triangle mesh crosses, and where: a CPU port of the Grog3D release's <c>grid_crossings.cu</c> kernel, itself the geometric core of
/// O-Voxel's <c>intersect_qef</c>. For each axis <c>a</c> and each lattice line along it that passes through a triangle (a 2-D point-in-triangle test in the
/// other two axes), the crossing marks the four cells that share that edge and flags the one at the lower corner of the other two axes.
/// <para>The mesh is in the unit cube <c>[-0.5, 0.5]^3</c> (shifted here to <c>[0, 1]</c>) on a lattice of <c>resolution</c> cells per axis. Triangles longer than
/// <see cref="MaxLatticeSpan"/> lattice lines on an axis are truncated and counted, as in the kernel; subdivide them first (<see cref="LongFaceBisector"/>).
/// The records come out in a fixed order (triangle, axis, lattice line), whatever the thread count.</para>
/// </summary>
public static class GridCrossings
{
    /// <summary>Lattice lines per axis a triangle may span before it is truncated (the kernel's <c>kMaxLatticeSpan</c>).</summary>
    public const int MaxLatticeSpan = 5;

    private const int CellsPerCrossing = 4;

    /// <summary>Finds the crossings of a mesh in the unit cube.</summary>
    /// <param name="vertices">Vertex positions <c>[V·3]</c> in <c>[-0.5, 0.5]</c>.</param>
    /// <param name="faces">Triangle vertex indices <c>[F·3]</c>.</param>
    /// <param name="resolution">Cells per axis.</param>
    /// <param name="cancellationToken">Observed between batches of triangles.</param>
    public static GridCrossingRecords Find(float[] vertices, int[] faces, int resolution, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(vertices);
        ArgumentNullException.ThrowIfNull(faces);
        ArgumentOutOfRangeException.ThrowIfLessThan(resolution, 1);
        if (vertices.Length % 3 != 0 || faces.Length % 3 != 0)
        {
            throw new ArgumentException("Vertices and faces must be flat arrays of triples.");
        }

        int faceCount = faces.Length / 3;
        float voxel = 1f / resolution;
        int[] counts = new int[faceCount];
        int[] truncated = new int[1];

        // Pass one counts the crossings of each triangle, pass two writes them at the prefix-sum offsets: the output order does not depend on the schedule.
        ParallelOptions options = new() { CancellationToken = cancellationToken };
        Parallel.For(0, faceCount, options, f =>
        {
            Span<float> tri = stackalloc float[9];
            Load(vertices, faces, f, tri);
            counts[f] = Walk(tri, voxel, resolution, null, 0, truncated);
        });

        long[] offsets = new long[faceCount + 1];
        for (int f = 0; f < faceCount; f++)
        {
            offsets[f + 1] = offsets[f] + counts[f];
        }

        long records = offsets[faceCount] * CellsPerCrossing;
        if (records > int.MaxValue)
        {
            throw new InvalidOperationException($"The mesh has {records:N0} crossing records, more than one pass can hold; reduce the face count.");
        }

        long[] keys = new long[records];
        sbyte[] flags = new sbyte[records];
        float[] points = new float[records * 3];
        Records sink = new(keys, flags, points);
        int[] ignored = new int[1];
        Parallel.For(0, faceCount, options, f =>
        {
            if (counts[f] == 0)
            {
                return;
            }

            Span<float> tri = stackalloc float[9];
            Load(vertices, faces, f, tri);
            Walk(tri, voxel, resolution, sink, offsets[f] * CellsPerCrossing, ignored);
        });

        return new GridCrossingRecords(keys, flags, points, resolution, truncated[0]);
    }

    // The triangle's nine coordinates, shifted into [0, 1]: vertex k, axis d at k * 3 + d.
    private static void Load(float[] vertices, int[] faces, int f, Span<float> t)
    {
        for (int k = 0; k < 3; k++)
        {
            int v = faces[f * 3 + k] * 3;
            t[k * 3] = vertices[v] + 0.5f;
            t[k * 3 + 1] = vertices[v + 1] + 0.5f;
            t[k * 3 + 2] = vertices[v + 2] + 0.5f;
        }
    }

    // Counts the crossings of one triangle when sink is null, else writes their records from slot `first`.
    private static int Walk(ReadOnlySpan<float> t, float voxel, int resolution, Records? sink, long first, int[] truncated)
    {
        int n = 0;
        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3;
            int c = (a + 2) % 3;
            LatticeRange(t, b, voxel, resolution, out int bLo, out int bHi, out bool truncB);
            LatticeRange(t, c, voxel, resolution, out int cLo, out int cHi, out bool truncC);
            if ((truncB || truncC) && a == 0)
            {
                Interlocked.Increment(ref truncated[0]);
            }

            for (int ib = bLo; ib < bHi; ib++)
            {
                for (int ic = cLo; ic < cHi; ic++)
                {
                    float pb = ib * voxel;
                    float pc = ic * voxel;
                    if (!LineCrossing(t, a, b, c, pb, pc, out float pa))
                    {
                        continue;
                    }

                    int ia = (int)MathF.Floor(pa / voxel);
                    if (ia < 0 || ia >= resolution)
                    {
                        continue;
                    }

                    if (sink is not null)
                    {
                        Write(sink, first + n * CellsPerCrossing, resolution, a, b, c, ia, ib, ic, pa, pb, pc);
                    }

                    n++;
                }
            }
        }

        return n;
    }

    private static void Write(Records sink, long slot, int resolution, int a, int b, int c, int ia, int ib, int ic, float pa, float pb, float pc)
    {
        Span<int> coord = stackalloc int[3];
        Span<float> p = stackalloc float[3];
        for (int db = 0; db < 2; db++)
        {
            for (int dc = 0; dc < 2; dc++)
            {
                long i = slot + db * 2 + dc;
                coord[a] = ia;
                coord[b] = ib - 1 + db;
                coord[c] = ic - 1 + dc;
                // A cell outside the grid keeps its record out of the reduction: the key is -1.
                bool inside = coord[0] >= 0 && coord[0] < resolution && coord[1] >= 0 && coord[1] < resolution && coord[2] >= 0 && coord[2] < resolution;
                sink.Keys[i] = inside ? ((long)coord[0] * resolution + coord[1]) * resolution + coord[2] : -1;
                sink.FlagAxis[i] = db == 0 && dc == 0 ? (sbyte)a : (sbyte)-1;
                p[a] = pa;
                p[b] = pb;
                p[c] = pc;
                sink.Points[i * 3] = p[0];
                sink.Points[i * 3 + 1] = p[1];
                sink.Points[i * 3 + 2] = p[2];
            }
        }
    }

    // The lattice lines [lo, hi) a triangle can cross along one axis: ceil(min / vs) .. floor(max / vs), clamped into the grid and to MaxLatticeSpan.
    private static void LatticeRange(ReadOnlySpan<float> t, int axis, float voxel, int resolution, out int lo, out int hi, out bool truncated)
    {
        float mn = MathF.Min(t[axis], MathF.Min(t[3 + axis], t[6 + axis]));
        float mx = MathF.Max(t[axis], MathF.Max(t[3 + axis], t[6 + axis]));
        int a = (int)MathF.Ceiling(mn / voxel);
        int b = (int)MathF.Floor(mx / voxel);

        // The flagged cell sits one line below the crossing, so a line at the grid's lower edge can only mark cells outside it.
        a = Math.Max(a, 1);
        b = Math.Min(b, resolution);
        truncated = b - a + 1 > MaxLatticeSpan;
        if (truncated)
        {
            b = a + MaxLatticeSpan - 1;
        }

        lo = a;
        hi = b + 1;
    }

    // The crossing of the triangle with the line {p[b] = pb, p[c] = pc} along axis a: a point-in-triangle test in the (b, c) plane with p[a] interpolated from the same weights.
    private static bool LineCrossing(ReadOnlySpan<float> t, int a, int b, int c, float pb, float pc, out float pa)
    {
        pa = 0f;
        float b0 = t[b], c0 = t[c];
        float b1 = t[3 + b], c1 = t[3 + c];
        float b2 = t[6 + b], c2 = t[6 + c];
        float area = (b1 - b0) * (c2 - c0) - (b2 - b0) * (c1 - c0);
        if (area == 0f)
        {
            return false;
        }

        float inv = 1f / area;
        float w0 = ((b1 - pb) * (c2 - pc) - (b2 - pb) * (c1 - pc)) * inv;
        float w1 = ((b2 - pb) * (c0 - pc) - (b0 - pb) * (c2 - pc)) * inv;
        float w2 = 1f - w0 - w1;
        if (w0 < 0f || w1 < 0f || w2 < 0f)
        {
            return false;
        }

        pa = w0 * t[a] + w1 * t[3 + a] + w2 * t[6 + a];
        return true;
    }

    private sealed record Records(long[] Keys, sbyte[] FlagAxis, float[] Points);
}
