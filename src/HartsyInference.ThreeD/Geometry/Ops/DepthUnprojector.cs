namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>Per-pixel depth maps of several posed cameras unprojected into one frame: the first camera's, optionally rotated again.</summary>
public static class DepthUnprojector
{
    /// <summary>The points of every pixel, <c>[views, height, width, 3]</c> in the first camera's frame (then rotated by <paramref name="frame"/>, rows = target axes, when given), and each
    /// pixel's confidence. Pixels whose confidence is not above <paramref name="confidenceThreshold"/> are NaN.</summary>
    /// <param name="depth"><c>[views, height, width]</c> metric depth along each camera's z axis.</param>
    /// <param name="confidence"><c>[views, height, width]</c>.</param>
    /// <param name="extrinsics"><c>[views, 3, 4]</c> world-to-camera, OpenCV axes.</param>
    /// <param name="intrinsics"><c>[views, 3, 3]</c> in pixels.</param>
    /// <param name="frame">A row-major 3x3 rotation, or empty for none.</param>
    /// <param name="roundToHalf">Round depth and confidence to half precision first, as a pipeline that trained on half-precision caches did; the geometry is double either way.</param>
    public static (double[] Points, float[] Confidence) Unproject(
        ReadOnlySpan<float> depth, ReadOnlySpan<float> confidence, ReadOnlySpan<float> extrinsics, ReadOnlySpan<float> intrinsics,
        int views, int height, int width, float confidenceThreshold, ReadOnlySpan<float> frame = default, bool roundToHalf = false)
    {
        long pixels = (long)views * height * width;
        if (views <= 0 || height <= 0 || width <= 0 || depth.Length != pixels || confidence.Length != pixels || extrinsics.Length != views * 12
            || intrinsics.Length != views * 9 || (!frame.IsEmpty && frame.Length != 9))
        {
            throw new ArgumentException($"Expected depth and confidence of {pixels} values, extrinsics of {views * 12}, intrinsics of {views * 9} and a frame of 9 or none.");
        }

        double[] e0 = new double[12];
        for (int i = 0; i < 12; i++)
        {
            e0[i] = extrinsics[i];
        }

        double[] points = new double[pixels * 3];
        float[] conf = new float[pixels];
        for (int v = 0; v < views; v++)
        {
            double[] r = new double[9], t = new double[3];
            for (int a = 0; a < 3; a++)
            {
                t[a] = extrinsics[v * 12 + a * 4 + 3];
                for (int b = 0; b < 3; b++)
                {
                    r[a * 3 + b] = extrinsics[v * 12 + a * 4 + b];
                }
            }

            double fx = intrinsics[v * 9], fy = intrinsics[v * 9 + 4], cx = intrinsics[v * 9 + 2], cy = intrinsics[v * 9 + 5];
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    long p = ((long)v * height + y) * width + x;
                    double d = roundToHalf ? (double)(Half)depth[(int)p] : depth[(int)p];
                    float c = roundToHalf ? (float)(Half)confidence[(int)p] : confidence[(int)p];
                    conf[p] = c;
                    if (!(c > confidenceThreshold))
                    {
                        points[p * 3] = points[p * 3 + 1] = points[p * 3 + 2] = double.NaN;
                        continue;
                    }

                    // camera-frame point, then world = R^T (camera - t), then into camera 0: E0 * world + t0
                    double c0 = (x - cx) * d / fx - t[0], c1 = (y - cy) * d / fy - t[1], c2 = d - t[2];
                    double w0 = c0 * r[0] + c1 * r[3] + c2 * r[6], w1 = c0 * r[1] + c1 * r[4] + c2 * r[7], w2 = c0 * r[2] + c1 * r[5] + c2 * r[8];
                    double p0 = e0[0] * w0 + e0[1] * w1 + e0[2] * w2 + e0[3], p1 = e0[4] * w0 + e0[5] * w1 + e0[6] * w2 + e0[7], p2 = e0[8] * w0 + e0[9] * w1 + e0[10] * w2 + e0[11];
                    if (!frame.IsEmpty)
                    {
                        (p0, p1, p2) = (frame[0] * p0 + frame[1] * p1 + frame[2] * p2, frame[3] * p0 + frame[4] * p1 + frame[5] * p2, frame[6] * p0 + frame[7] * p1 + frame[8] * p2);
                    }

                    points[p * 3] = p0;
                    points[p * 3 + 1] = p1;
                    points[p * 3 + 2] = p2;
                }
            }
        }

        return (points, conf);
    }
}
