namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>An axis-aligned cube <c>[Lo, Lo + Side)³</c> in the scene frame (<c>Cube</c> of <c>grog3d/utils/points.py</c>), in the float32 the release keeps it in.</summary>
public readonly record struct Grog3DCube(float LoX, float LoY, float LoZ, float Side)
{
    /// <summary>The cube over every finite point of <paramref name="points"/> (<c>[N, 3]</c> values, NaN where a pixel is not confident), padded by
    /// <see cref="Grog3DRelease.CubePadding"/> per side, and those points as float32 (<c>fit_cube</c>). Throws when no point is finite.</summary>
    public static (Grog3DCube Cube, float[] Points) Fit(ReadOnlySpan<double> points)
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
            throw new ArgumentException("No point is finite: no pixel passed the confidence threshold.", nameof(points));
        }

        float side = MathF.Max(hx - lx, MathF.Max(hy - ly, hz - lz)) * (float)(1.0 + 2.0 * Grog3DRelease.CubePadding);
        float half = side * 0.5f;
        return (new Grog3DCube((lx + hx) * 0.5f - half, (ly + hy) * 0.5f - half, (lz + hz) * 0.5f - half, side), [.. kept]);
    }

    /// <summary>Cube-normalised vertices (<c>[-0.5, 0.5]³</c>) back to the scene frame (<c>to_scene</c> without a gravity frame).</summary>
    public double[] ToScene(ReadOnlySpan<float> vertices)
    {
        double[] world = new double[vertices.Length];
        for (int i = 0; i < vertices.Length; i += 3)
        {
            world[i] = (vertices[i] + 0.5) * Side + LoX;
            world[i + 1] = (vertices[i + 1] + 0.5) * Side + LoY;
            world[i + 2] = (vertices[i + 2] + 0.5) * Side + LoZ;
        }

        return world;
    }
}
