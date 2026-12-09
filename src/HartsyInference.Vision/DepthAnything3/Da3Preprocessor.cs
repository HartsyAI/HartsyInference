using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>Depth Anything 3's input processing (upstream <c>InputProcessor</c>, <c>upper_bound_resize</c>): scale so the longest side is <c>processRes</c> (default 504;
/// OpenCV cubic when enlarging, area averaging when shrinking), round each side to the nearest multiple of 14 with a second small resize (ties go up), then ImageNet
/// mean/std. Views of different sizes are centre-cropped to the smallest height and width. Each resize rounds to 8 bits, as the PIL images between upstream's steps do.</summary>
public sealed class Da3Preprocessor
{
    /// <summary>Upstream's default <c>process_res</c>.</summary>
    public const int DefaultProcessRes = 504;
    private const int Patch = 14;
    private static readonly float[] Mean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] Std = [0.229f, 0.224f, 0.225f];

    private readonly int _processRes;

    public Da3Preprocessor(int processRes = DefaultProcessRes)
    {
        if (processRes < Patch) throw new ArgumentOutOfRangeException(nameof(processRes), processRes, $"Process resolution must be at least {Patch}.");
        _processRes = processRes;
    }

    /// <summary>The size one image is resized to: the longest side first, then each side to the nearest multiple of 14.</summary>
    public (int Width, int Height) ComputeSize(int width, int height) => Divisible(LongestSide(width, height));

    /// <summary>Resizes and normalizes the views (interleaved RGB24, each with its own size) into <c>[views, 3, H, W]</c>. Views of different sizes are centre-cropped to the
    /// smallest height and width after resizing.</summary>
    public unsafe Tensor Preprocess(IReadOnlyList<(byte[] Rgb, int Width, int Height)> views)
    {
        ArgumentNullException.ThrowIfNull(views);
        if (views.Count == 0) throw new ArgumentException("Give at least one view.", nameof(views));
        List<(byte[] Pixels, int Width, int Height)> resized = [];
        foreach ((byte[] rgb, int width, int height) in views)
        {
            if (width <= 0 || height <= 0 || rgb.Length != (long)width * height * 3)
                throw new ArgumentException($"A view's pixel data ({rgb.Length} bytes) does not match {width}x{height}x3.", nameof(views));
            (int w1, int h1) = LongestSide(width, height);
            byte[] pixels = w1 == width && h1 == height ? rgb : Resize(rgb, width, height, w1, h1, upscale: (double)_processRes / Math.Max(width, height) > 1.0);
            (int w2, int h2) = Divisible((w1, h1));
            if (w2 != w1 || h2 != h1) pixels = Resize(pixels, w1, h1, w2, h2, upscale: w2 > w1 || h2 > h1);
            resized.Add((pixels, w2, h2));
        }

        int outW = resized.Min(v => v.Width), outH = resized.Min(v => v.Height);
        Tensor output = new(new TensorShape(resized.Count, 3, outH, outW), DType.F32);
        float* dst = (float*)output.DataPointer;
        long plane = (long)outH * outW;
        for (int v = 0; v < resized.Count; v++)
        {
            (byte[] pixels, int width, int height) = resized[v];
            int left = Math.Max(0, (width - outW) / 2), top = Math.Max(0, (height - outH) / 2);
            for (int y = 0; y < outH; y++)
            {
                for (int x = 0; x < outW; x++)
                {
                    long at = ((long)(y + top) * width + x + left) * 3;
                    for (int c = 0; c < 3; c++) dst[((long)v * 3 + c) * plane + (long)y * outW + x] = (pixels[at + c] / 255f - Mean[c]) / Std[c];
                }
            }
        }
        return output;
    }

    private (int Width, int Height) LongestSide(int width, int height)
    {
        int longest = Math.Max(width, height);
        if (longest == _processRes) return (width, height);
        double scale = _processRes / (double)longest;
        return (Math.Max(1, (int)Math.Round(width * scale, MidpointRounding.ToEven)), Math.Max(1, (int)Math.Round(height * scale, MidpointRounding.ToEven)));
    }

    private static (int Width, int Height) Divisible((int Width, int Height) size) => (Nearest(size.Width), Nearest(size.Height));

    private static int Nearest(int value)
    {
        int down = value / Patch * Patch, up = down + Patch;
        return Math.Max(1, Math.Abs(up - value) <= Math.Abs(value - down) ? up : down);
    }

    // cv2.resize of interleaved RGB24: OpenCV's cubic (A = -0.75) when enlarging, pixel-area averaging when shrinking.
    private static byte[] Resize(byte[] src, int srcW, int srcH, int dstW, int dstH, bool upscale) =>
        upscale ? Cubic(src, srcW, srcH, dstW, dstH) : Area(src, srcW, srcH, dstW, dstH);

    // OpenCV's cubic (A = -0.75, no antialiasing) through the engine's shared resampler; border taps are renormalised there where OpenCV replicates the edge.
    private static byte[] Cubic(byte[] src, int srcW, int srcH, int dstW, int dstH)
    {
        float[] resized = new float[dstW * dstH * 3];
        Resample.BicubicHwc8(src, srcW, srcH, 3, resized, dstW, dstH, -0.75f, antialias: false);
        byte[] dst = new byte[resized.Length];
        for (int i = 0; i < dst.Length; i++) dst[i] = ToByte(resized[i]);
        return dst;
    }

    private static byte[] Area(byte[] src, int srcW, int srcH, int dstW, int dstH)
    {
        byte[] dst = new byte[dstW * dstH * 3];
        double scaleX = (double)srcW / dstW, scaleY = (double)srcH / dstH;
        for (int oy = 0; oy < dstH; oy++)
        {
            double y0 = oy * scaleY, y1 = Math.Min((oy + 1) * scaleY, srcH);
            for (int ox = 0; ox < dstW; ox++)
            {
                double x0 = ox * scaleX, x1 = Math.Min((ox + 1) * scaleX, srcW);
                double sum0 = 0, sum1 = 0, sum2 = 0, total = 0;
                for (int y = (int)y0; y < Math.Ceiling(y1); y++)
                {
                    double weightY = Math.Min(y + 1, y1) - Math.Max(y, y0);
                    for (int x = (int)x0; x < Math.Ceiling(x1); x++)
                    {
                        double weight = weightY * (Math.Min(x + 1, x1) - Math.Max(x, x0));
                        long at = ((long)y * srcW + x) * 3;
                        sum0 += weight * src[at]; sum1 += weight * src[at + 1]; sum2 += weight * src[at + 2];
                        total += weight;
                    }
                }
                long to = ((long)oy * dstW + ox) * 3;
                dst[to] = ToByte((float)(sum0 / total)); dst[to + 1] = ToByte((float)(sum1 / total)); dst[to + 2] = ToByte((float)(sum2 / total));
            }
        }
        return dst;
    }

    private static byte ToByte(float value) => (byte)Math.Clamp((int)MathF.Round(value, MidpointRounding.ToEven), 0, 255);
}
