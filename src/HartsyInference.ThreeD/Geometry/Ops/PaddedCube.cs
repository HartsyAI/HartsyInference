namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>An axis-aligned cube <c>[Lo, Lo + Side)³</c> in float32, such as the box a scene's points are normalised into before they are binned into a voxel lattice.</summary>
public readonly record struct PaddedCube(float LoX, float LoY, float LoZ, float Side)
{
    /// <summary>The cube over every finite point of <paramref name="points"/> (<c>[N, 3]</c> values, NaN where there is none), its side the largest extent grown by
    /// <paramref name="padding"/> of itself on each side, and those points as float32. Throws when no point is finite.</summary>
    public static (PaddedCube Cube, float[] Points) Fit(ReadOnlySpan<double> points, double padding)
    {
        if (points.Length % 3 != 0)
        {
            throw new ArgumentException($"Points are [N, 3] values; got {points.Length}.", nameof(points));
        }

        List<float> kept = new(points.Length);
        float lx = float.PositiveInfinity, ly = float.PositiveInfinity, lz = float.PositiveInfinity;
        float hx = float.NegativeInfinity, hy = float.NegativeInfinity, hz = float.NegativeInfinity;
        for (int i = 0; i < points.Length; i += 3)
        {
            double x = points[i], y = points[i + 1], z = points[i + 2];
            if (!double.IsFinite(x) || !double.IsFinite(y) || !double.IsFinite(z))
            {
                continue;
            }

            float fx = (float)x, fy = (float)y, fz = (float)z;
            kept.Add(fx);
            kept.Add(fy);
            kept.Add(fz);
            lx = MathF.Min(lx, fx);
            ly = MathF.Min(ly, fy);
            lz = MathF.Min(lz, fz);
            hx = MathF.Max(hx, fx);
            hy = MathF.Max(hy, fy);
            hz = MathF.Max(hz, fz);
        }

        if (kept.Count == 0)
        {
            throw new ArgumentException("No point is finite.", nameof(points));
        }

        float side = MathF.Max(hx - lx, MathF.Max(hy - ly, hz - lz)) * (float)(1.0 + 2.0 * padding);
        float half = side * 0.5f;
        return (new PaddedCube((lx + hx) * 0.5f - half, (ly + hy) * 0.5f - half, (lz + hz) * 0.5f - half, side), [.. kept]);
    }

    /// <summary>The cube's lower corner on <paramref name="axis"/> (0, 1, 2).</summary>
    public float Lo(int axis) => axis == 0 ? LoX : axis == 1 ? LoY : LoZ;

    /// <summary>True when the point lies in the cube; <paramref name="cell"/> is its flat x-major voxel of a <paramref name="resolution"/>³ lattice over the cube.</summary>
    public bool TryVoxelId(ReadOnlySpan<double> point, int resolution, out int cell)
    {
        cell = 0;
        if (!double.IsFinite(point[0]) || !double.IsFinite(point[1]) || !double.IsFinite(point[2]))
        {
            return false;
        }

        long id = 0;
        for (int a = 0; a < 3; a++)
        {
            double unit = (point[a] - Lo(a)) / Side;
            double c = Math.Floor(unit * resolution);
            if (!(c >= 0 && c < resolution))
            {
                return false;
            }

            id = id * resolution + (long)c;
        }

        cell = (int)id;
        return true;
    }
}
