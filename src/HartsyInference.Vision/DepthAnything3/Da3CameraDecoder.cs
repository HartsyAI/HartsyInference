using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>One view's camera: world-to-camera <c>[R | t]</c> (3×4, row-major, OpenCV frame: x right, y down, z forward) and pinhole intrinsics in pixels.</summary>
public sealed record Da3Camera(double[] WorldToCamera, double Fx, double Fy, double Cx, double Cy)
{
    /// <summary>The camera a pose encoding <c>[tx, ty, tz, qx, qy, qz, qw, fovH, fovW]</c> describes for an image of <paramref name="height"/>×<paramref name="width"/>
    /// (upstream <c>pose_encoding_to_extri_intri</c>, then <c>affine_inverse</c>): the network regresses camera-to-world, and the result is its inverse.</summary>
    public static Da3Camera FromPoseEncoding(ReadOnlySpan<float> encoding, int height, int width)
    {
        double tx = encoding[0], ty = encoding[1], tz = encoding[2];
        double i = encoding[3], j = encoding[4], k = encoding[5], r = encoding[6];
        double twoS = 2.0 / (i * i + j * j + k * k + r * r);
        // Camera-to-world rotation from the scalar-last quaternion, row-major.
        double[] c2w =
        [
            1 - twoS * (j * j + k * k), twoS * (i * j - k * r), twoS * (i * k + j * r),
            twoS * (i * j + k * r), 1 - twoS * (i * i + k * k), twoS * (j * k - i * r),
            twoS * (i * k - j * r), twoS * (j * k + i * r), 1 - twoS * (i * i + j * j),
        ];
        double[] t = [tx, ty, tz];
        // The inverse of [R | t] is [Rᵀ | -Rᵀ t].
        double[] w2c = new double[12];
        for (int row = 0; row < 3; row++)
        {
            double translation = 0;
            for (int col = 0; col < 3; col++)
            {
                w2c[row * 4 + col] = c2w[col * 3 + row];
                translation -= c2w[col * 3 + row] * t[col];
            }
            w2c[row * 4 + 3] = translation;
        }
        double fy = height / 2.0 / Math.Max(Math.Tan(encoding[7] / 2.0), 1e-6);
        double fx = width / 2.0 / Math.Max(Math.Tan(encoding[8] / 2.0), 1e-6);
        return new Da3Camera(w2c, fx, fy, width / 2.0, height / 2.0);
    }
}

/// <summary>Depth Anything 3's <c>CameraDec</c>: the last tap's camera token (<c>[views, 2C]</c>) through two Linear + ReLU layers, then one Linear each for translation (3),
/// rotation quaternion (4) and the two fields of view (2, ReLU). Returns <c>[views, 9]</c> pose encodings.</summary>
internal sealed class Da3CameraDecoder
{
    private Tensor? _w0, _b0, _w1, _b1, _tW, _tB, _qW, _qB, _fW, _fB;

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        string p = prefix + ".";
        _w0 = Dinov2VisionEncoder.F32(w[p + "backbone.0.weight"]); _b0 = Dinov2VisionEncoder.F32(w[p + "backbone.0.bias"]);
        _w1 = Dinov2VisionEncoder.F32(w[p + "backbone.2.weight"]); _b1 = Dinov2VisionEncoder.F32(w[p + "backbone.2.bias"]);
        _tW = Dinov2VisionEncoder.F32(w[p + "fc_t.weight"]); _tB = Dinov2VisionEncoder.F32(w[p + "fc_t.bias"]);
        _qW = Dinov2VisionEncoder.F32(w[p + "fc_qvec.weight"]); _qB = Dinov2VisionEncoder.F32(w[p + "fc_qvec.bias"]);
        _fW = Dinov2VisionEncoder.F32(w[p + "fc_fov.0.weight"]); _fB = Dinov2VisionEncoder.F32(w[p + "fc_fov.0.bias"]);
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_w0, _b0, _w1, _b1, _tW, _tB, _qW, _qB, _fW, _fB];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }

    /// <summary>The pose encodings <c>[views·9]</c>, view-major: translation, quaternion (x, y, z, w), field of view along the height and along the width (radians).</summary>
    public float[] Forward(IBackend backend, Tensor cameraToken)
    {
        int views = (int)cameraToken.Shape[0], width = (int)cameraToken.Shape[1];
        Tensor h = Linear(backend, cameraToken, _w0!, _b0!, relu: true);
        Tensor h2 = Linear(backend, h, _w1!, _b1!, relu: true);
        h.Dispose();
        using Tensor translation = Linear(backend, h2, _tW!, _tB!, relu: false);
        using Tensor quaternion = Linear(backend, h2, _qW!, _qB!, relu: false);
        using Tensor fov = Linear(backend, h2, _fW!, _fB!, relu: true);
        h2.Dispose();
        ReadOnlySpan<float> t = translation.AsReadOnlySpan<float>(), q = quaternion.AsReadOnlySpan<float>(), f = fov.AsReadOnlySpan<float>();
        float[] encoding = new float[views * 9];
        for (int v = 0; v < views; v++)
        {
            t.Slice(v * 3, 3).CopyTo(encoding.AsSpan(v * 9, 3));
            q.Slice(v * 4, 4).CopyTo(encoding.AsSpan(v * 9 + 3, 4));
            f.Slice(v * 2, 2).CopyTo(encoding.AsSpan(v * 9 + 7, 2));
        }
        _ = width;
        return encoding;
    }

    private static Tensor Linear(IBackend backend, Tensor input, Tensor weight, Tensor bias, bool relu)
    {
        Tensor output = new(new TensorShape(input.Shape[0], weight.Shape[0]), DType.F32);
        backend.Linear(output, input, weight, bias);
        if (!relu) return output;
        Tensor activated = new(output.Shape, DType.F32);
        backend.LeakyRelu(activated, output, 0f);
        output.Dispose();
        return activated;
    }
}
