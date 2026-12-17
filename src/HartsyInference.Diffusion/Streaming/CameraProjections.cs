namespace HartsyInference.Diffusion.Streaming;

/// <summary>Each frame's projection <c>P = K·V</c> (world to picture) and its inverse, for an attention that places its tokens by their cameras.
/// The views are taken relative to a base frame's, so only the motion between frames counts. Row-major 4x4 matrices, computed in double.</summary>
internal static class CameraProjections
{
    /// <summary>Row-major values per matrix.</summary>
    public const int Values = 16;

    /// <summary>Writes the projection of <paramref name="camera"/>, seen from <paramref name="origin"/>, and its inverse.</summary>
    public static void Compute(FrameCamera camera, FrameCamera origin, Span<double> projection, Span<double> inverse)
    {
        Span<double> view = stackalloc double[Values], toWorld = stackalloc double[Values], relative = stackalloc double[Values];
        Widen(origin.WorldToCamera.Span, view);
        InvertRigid(view, toWorld);
        Widen(camera.WorldToCamera.Span, view);
        Multiply(view, toWorld, relative);

        (double fx, double fy) = (camera.FocalX, camera.FocalY);
        (double cx, double cy) = (camera.CentreX - 0.5, camera.CentreY - 0.5);
        Span<double> lens = stackalloc double[Values];
        Lens(lens, fx, fy, cx, cy);
        Multiply(lens, relative, projection);
        Lens(lens, 1 / fx, 1 / fy, -cx / fx, -cy / fy);
        InvertRigid(relative, toWorld);
        Multiply(toWorld, lens, inverse);
    }

    private static void Lens(Span<double> matrix, double fx, double fy, double cx, double cy)
    {
        matrix.Clear();
        (matrix[0], matrix[2], matrix[5], matrix[6], matrix[10], matrix[15]) = (fx, cx, fy, cy, 1, 1);
    }

    private static void Widen(ReadOnlySpan<float> from, Span<double> to)
    {
        for (int i = 0; i < Values; i++) to[i] = from[i];
    }

    // [R | t]^-1 = [R^T | -R^T t].
    private static void InvertRigid(ReadOnlySpan<double> pose, Span<double> result)
    {
        result.Clear();
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
            {
                result[4 * r + c] = pose[4 * c + r];
                result[4 * r + 3] -= pose[4 * c + r] * pose[4 * c + 3];
            }
        }
        result[15] = 1;
    }

    private static void Multiply(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
    {
        for (int r = 0; r < 4; r++)
        {
            for (int c = 0; c < 4; c++)
            {
                double sum = 0;
                for (int i = 0; i < 4; i++) sum += a[4 * r + i] * b[4 * i + c];
                result[4 * r + c] = sum;
            }
        }
    }
}
