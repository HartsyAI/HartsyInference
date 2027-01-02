namespace HartsyInference.ThreeD.Paint;

/// <summary>Projects one generated view back onto the texels it sees (<c>MeshRender.back_project</c>, <c>back_sample</c> mode). A texel is
/// painted when its point is inside the view, matches the view's depth, faces the camera within the angle limit and lies away from the
/// silhouette and depth edges; the colour is a bilinear sample and the weight is the viewing-angle cosine.</summary>
public static class PaintBackProjector
{
    // A view whose visible depth spans less than this is flat; normalising it would only amplify rounding noise into edges.
    private const float FlatDepthRange = 1e-4f;

    /// <summary>Back-projects <paramref name="image"/> (<paramref name="channels"/> floats per pixel in [0, 1], square, row 0 first).</summary>
    public static PaintViewBake Project(PaintViewRenderer renderer, PaintTexelSurface surface, ReadOnlySpan<float> image, int resolution, int channels,
        double elevationDegrees, double azimuthDegrees, PaintBakeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(renderer);
        ArgumentNullException.ThrowIfNull(surface);
        if (image.Length != resolution * resolution * channels)
            throw new ArgumentException("The image size does not match resolution and channels.", nameof(image));
        options ??= new PaintBakeOptions();
        PaintMeshFrame frame = renderer.Frame;
        PaintViewProjection view = renderer.Project(elevationDegrees, azimuthDegrees);
        ViewRaster raster = ViewRasterizer.Rasterize(view.Clip, frame.Indices, resolution, resolution, cancellationToken);

        float[] depth = InterpolateDepth(raster, view.Camera, frame.Indices);
        float[] cosine = ViewCosines(view.Camera, frame.Indices, options.AngleThresholdDegrees);
        bool[] trusted = TrustedMask(raster, depth, options, resolution);

        double scale = 1.0 / (PaintCamera.OrthoScale * 0.5);
        double[] w2c = view.WorldToCamera;
        PaintViewBake bake = new(surface.Count, channels);
        float[] imageArray = image.ToArray();
        ParallelOptions parallel = new() { CancellationToken = cancellationToken };
        Parallel.For(0, surface.Count, parallel, i =>
        {
            (double cx, double cy, double cz, _) = PaintCamera.Transform(w2c, surface.Positions[i * 3], surface.Positions[i * 3 + 1], surface.Positions[i * 3 + 2]);
            double vx = cx * scale, vy = cy * scale;
            if (vx > 1.0 || vx < -1.0 || vy > 1.0 || vy < -1.0)
                return;
            int px = Math.Clamp((int)((vx * 0.5 + 0.5) * resolution), 0, resolution - 1);
            int py = Math.Clamp((int)((vy * 0.5 + 0.5) * resolution), 0, resolution - 1);
            int pixel = py * resolution + px;
            if (!trusted[pixel] || !(Math.Abs(cz - depth[pixel]) < options.DepthThreshold)
                || !surface.TryVisibleTriangle(i, raster.FaceIds[pixel], out int triangle) || !(cosine[triangle] > 0f)
                || surface.Occluded(triangle, raster.FaceIds, resolution, px, py, view.Camera, cx, cy, cz))
                return;
            // The rasterizer spans [0, resolution - 1]. A pixel on the far side of a silhouette or fold
            // can pass the nearest-sample test but must not contribute its colour to this texel.
            int span = options.MatchUpstreamSampling ? resolution : resolution - 1;
            double x = Math.Min((vx * 0.5 + 0.5) * span, resolution - 1), y = Math.Min((vy * 0.5 + 0.5) * span, resolution - 1);
            int x0 = (int)x, y0 = (int)y;
            double wx = x - x0, wy = y - y0;
            double sum = 0;
            for (int dy = 0; dy <= 1; dy++)
            {
                for (int dx = 0; dx <= 1; dx++)
                {
                    double w = (dx == 0 ? 1 - wx : wx) * (dy == 0 ? 1 - wy : wy);
                    int p = (y0 + dy) * resolution + x0 + dx;
                    if (w <= 0)
                        continue;
                    if (!options.MatchUpstreamSampling && (!trusted[p] || !(Math.Abs(cz - depth[p]) < options.DepthThreshold)
                        || !surface.TryVisibleTriangle(i, raster.FaceIds[p], out _)))
                        continue;
                    sum += w;
                    for (int c = 0; c < channels; c++)
                        bake.Colors[i * channels + c] += (float)(w * imageArray[p * channels + c]);
                }
            }
            if (sum <= 0)
                return;
            for (int c = 0; c < channels; c++)
                bake.Colors[i * channels + c] /= (float)sum;
            bake.Weights[i] = cosine[triangle];
        });
        return bake;
    }

    private static float[] InterpolateDepth(ViewRaster raster, float[] camera, int[] indices)
    {
        float[] z = new float[camera.Length / 3];
        for (int i = 0; i < z.Length; i++)
            z[i] = camera[i * 3 + 2];
        return raster.Interpolate(z, indices, 1);
    }

    private static float[] ViewCosines(float[] camera, int[] indices, double angleThresholdDegrees)
    {
        float threshold = (float)Math.Cos(angleThresholdDegrees * Math.PI / 180.0);
        float[] faceCosine = new float[indices.Length / 3];
        for (int t = 0; t < faceCosine.Length; t++)
        {
            int a = indices[t * 3] * 3, b = indices[t * 3 + 1] * 3, c = indices[t * 3 + 2] * 3;
            float e1x = camera[b] - camera[a], e1y = camera[b + 1] - camera[a + 1], e1z = camera[b + 2] - camera[a + 2];
            float e2x = camera[c] - camera[a], e2y = camera[c + 1] - camera[a + 1], e2z = camera[c + 2] - camera[a + 2];
            float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            float len = MathF.Sqrt(nx * nx + ny * ny + nz * nz);
            float cos = len > 1e-12f ? -nz / len : 0f;
            faceCosine[t] = cos < threshold ? 0f : cos;
        }
        return faceCosine;
    }

    private static bool[] TrustedMask(ViewRaster raster, float[] depth, PaintBakeOptions options, int resolution)
    {
        int count = raster.FaceIds.Length;
        bool[] visible = new bool[count];
        float min = float.MaxValue, max = float.MinValue;
        for (int p = 0; p < count; p++)
            if (raster.FaceIds[p] > 0)
            {
                visible[p] = true;
                min = MathF.Min(min, depth[p]);
                max = MathF.Max(max, depth[p]);
            }
        int radius = (int)(options.UnreliableBoundaryScale / 512.0 * resolution);
        if (radius <= 0)
            return visible;

        bool[] hole = new bool[count];
        byte[] depthImage = new byte[count];
        float range = max - min;
        for (int p = 0; p < count; p++)
        {
            hole[p] = !visible[p];
            if (visible[p])
                depthImage[p] = range > FlatDepthRange ? (byte)Math.Clamp((int)((depth[p] - min) / range * 255f), 0, 255) : (byte)0;
        }
        bool[] nearHole = PaintImageFilters.Dilate(hole, resolution, resolution, radius);
        bool[] nearEdge = PaintImageFilters.Dilate(
            PaintImageFilters.Edges(depthImage, resolution, resolution, options.DepthEdgeThresholds.Low, options.DepthEdgeThresholds.High),
            resolution, resolution, radius);
        for (int p = 0; p < count; p++)
            visible[p] &= !nearHole[p] && !nearEdge[p];
        return visible;
    }
}
