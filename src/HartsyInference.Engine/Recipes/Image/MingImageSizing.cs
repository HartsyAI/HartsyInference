using HartsyInference.Core.Imaging;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Upstream's text-to-image size rules, ported as data, pinned at inclusionAI/Ming-Image@041945f5:
/// <c>infer.py</c> <c>resolve_t2i_size</c> (the paired width and height, the 1:4 to 4:1 ratio, the bucket of
/// <c>round(sqrt(w·h))</c> among 1024 and 2048), <c>bailingmm_utils.py</c> <c>get_default_image_gen_hw</c> and <c>process_ratio</c>
/// (the generation size from the aspect tables of the bucket), and <c>infer.py</c>'s LANCZOS resize of the output to the requested size.
/// The model generates at the table size, so the latent and the image-token count come from that size, and the output is resized.
/// <para>The 512 and 672 tables are not ported: they serve the other buckets, and text-to-image only uses 1024 and 2048.</para></summary>
internal static class MingImageSizing
{
    /// <summary>The narrowest and widest accepted width-to-height ratio (upstream: <c>0.25 &lt;= width / height &lt;= 4.0</c>).</summary>
    public const double MinRatio = 0.25;
    public const double MaxRatio = 4.0;

    /// <summary>One aspect-table row: <c>height / width</c> (the upstream key) and the generation <c>[height, width]</c>.</summary>
    private readonly record struct AspectEntry(double Ratio, int Height, int Width);

    /// <summary>The plan for one requested size: the bucket, the generation size the model runs at, and the requested output size.</summary>
    public readonly record struct Plan(int Width, int Height, int Bucket, int GenerationWidth, int GenerationHeight)
    {
        /// <summary>True when the output needs the LANCZOS resize from the generation size.</summary>
        public bool NeedsResize => GenerationWidth != Width || GenerationHeight != Height;
    }

    /// <summary>The plan for a requested <paramref name="width"/> by <paramref name="height"/>.</summary>
    /// <exception cref="NotSupportedException">The ratio is outside 1:4 to 4:1 (named "Width/Height").</exception>
    public static Plan PlanFor(int width, int height)
    {
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Width and height must be positive; got {width}x{height}.");
        double ratio = (double)width / height;
        if (ratio < MinRatio || ratio > MaxRatio)
        {
            throw new NotSupportedException(
                $"Ming-Image does not support a {width}x{height} size (Width/Height): the width-to-height ratio {ratio:0.####} is outside upstream's 1:4 to 4:1 range.");
        }
        int bucket = BucketFor(width, height);
        double? aspect = width != height ? ratio : null;
        (int generationWidth, int generationHeight) = GenerationSize(bucket, aspect);
        return new Plan(width, height, bucket, generationWidth, generationHeight);
    }

    /// <summary>The bucket for a requested size: the one of 1024 and 2048 nearest <c>round(sqrt(w·h))</c>, ties to the smaller
    /// (<c>resolve_task_resolution</c>; Python's <c>round</c> and C#'s default rounding both round half to even).</summary>
    public static int BucketFor(int width, int height)
    {
        long requested = (long)Math.Round(Math.Sqrt((double)width * height));
        return Math.Abs(1024 - requested) <= Math.Abs(2048 - requested) ? 1024 : 2048;
    }

    /// <summary>The generation <c>(width, height)</c> for a bucket and an aspect ratio (<c>width / height</c>, or null for square):
    /// <c>get_default_image_gen_hw</c> with the 512-high reference, whose width is <c>int(512 · aspect)</c> (truncated), and the
    /// table entry whose key is nearest to <c>512 / width</c> (the first one on a tie).</summary>
    public static (int Width, int Height) GenerationSize(int bucket, double? aspect)
    {
        double value = aspect ?? 1.0;
        int referenceWidth = (int)(512.0 * value);
        double target = 512.0 / referenceWidth;
        AspectEntry[] table = bucket switch
        {
            1024 => Table1024,
            2048 => Table2048,
            _ => throw new ArgumentOutOfRangeException(nameof(bucket), bucket, "Text-to-image buckets are 1024 and 2048."),
        };
        AspectEntry best = table[0];
        double bestDistance = double.PositiveInfinity;
        foreach (AspectEntry entry in table)
        {
            double distance = Math.Abs(entry.Ratio - target);
            if (distance < bestDistance)
            {
                best = entry;
                bestDistance = distance;
            }
        }
        return (best.Width, best.Height);
    }

    /// <summary>Resizes one generation-size 8-bit plane (<paramref name="channels"/> interleaved) to the requested size, with
    /// PIL's LANCZOS as upstream does (<c>infer.py</c> <c>image.resize(requested_size, LANCZOS)</c>).</summary>
    public static byte[] ResizeLanczos(byte[] source, int sourceWidth, int sourceHeight, int channels, int width, int height)
    {
        byte[] output = new byte[(long)width * height * channels];
        Resample.LanczosPil8(source, sourceWidth, sourceHeight, channels, output, width, height);
        return output;
    }

    // ASPECT_RATIO_1024 in bailingmm_utils.py process_ratio (ratio key, then [height, width]); 66 entries, in source order.
    private static readonly AspectEntry[] Table1024 =
    [
        new(0.25, 512, 2048),
        new(0.26, 512, 1984),
        new(0.27, 512, 1920),
        new(0.28, 512, 1856),
        new(0.32, 576, 1792),
        new(0.33, 576, 1728),
        new(0.35, 576, 1664),
        new(0.4, 640, 1600),
        new(0.42, 640, 1536),
        new(0.48, 704, 1472),
        new(0.5, 704, 1408),
        new(0.52, 704, 1344),
        new(0.5581, 768, 1376),
        new(0.5625, 720, 1280),
        new(0.5647, 768, 1360),
        new(0.57, 768, 1344),
        new(0.6, 768, 1280),
        new(0.622, 816, 1312),
        new(0.625, 800, 1280),
        new(0.65, 832, 1280),
        new(0.6582, 832, 1264),
        new(0.6667, 832, 1248),
        new(0.6709, 848, 1264),
        new(0.68, 832, 1216),
        new(0.7013, 864, 1232),
        new(0.72, 832, 1152),
        new(0.7467, 896, 1200),
        new(0.75, 864, 1152),
        new(0.7568, 896, 1184),
        new(0.78, 896, 1152),
        new(0.8, 896, 1120),
        new(0.8056, 928, 1152),
        new(0.82, 896, 1088),
        new(0.88, 960, 1088),
        new(0.94, 960, 1024),
        new(0.9846, 1024, 1040),
        new(1.0, 1024, 1024),
        new(1.07, 1024, 960),
        new(1.13, 1088, 960),
        new(1.21, 1088, 896),
        new(1.2414, 1152, 928),
        new(1.25, 1120, 896),
        new(1.2807, 1168, 912),
        new(1.29, 1152, 896),
        new(1.3333, 1152, 864),
        new(1.3393, 1200, 896),
        new(1.38, 1152, 832),
        new(1.46, 1216, 832),
        new(1.4906, 1264, 848),
        new(1.5, 1248, 832),
        new(1.6, 1280, 800),
        new(1.67, 1280, 768),
        new(1.75, 1344, 768),
        new(1.7708, 1360, 768),
        new(1.7778, 1280, 720),
        new(2.0, 1408, 704),
        new(2.09, 1472, 704),
        new(2.4, 1536, 640),
        new(2.5, 1600, 640),
        new(2.89, 1664, 576),
        new(3.0, 1728, 576),
        new(3.11, 1792, 576),
        new(3.62, 1856, 512),
        new(3.75, 1920, 512),
        new(3.88, 1984, 512),
        new(4.0, 2048, 512),
    ];

    // ASPECT_RATIO_2048 in bailingmm_utils.py process_ratio (ratio key, then [height, width]); 77 entries, in source order.
    private static readonly AspectEntry[] Table2048 =
    [
        new(0.25, 1024, 4096),
        new(0.26, 1024, 3968),
        new(0.27, 1024, 3840),
        new(0.28, 1024, 3712),
        new(0.32, 1152, 3584),
        new(0.33, 1152, 3456),
        new(0.35, 1152, 3328),
        new(0.4, 1280, 3200),
        new(0.42, 1280, 3072),
        new(0.48, 1408, 2944),
        new(0.5, 1408, 2816),
        new(0.52, 1408, 2688),
        new(0.5625, 1440, 2560),
        new(0.57, 1536, 2688),
        new(0.6, 1536, 2560),
        new(0.6667, 1664, 2496),
        new(0.68, 1664, 2432),
        new(0.72, 1664, 2304),
        new(0.75, 1824, 2432),
        new(0.78, 1792, 2304),
        new(0.7917, 1824, 2304),
        new(0.8, 1792, 2240),
        new(0.82, 1792, 2176),
        new(0.88, 1920, 2176),
        new(0.94, 1920, 2048),
        new(1.0, 2048, 2048),
        new(1.07, 2048, 1920),
        new(1.13, 2176, 1920),
        new(1.21, 2176, 1792),
        new(1.25, 2240, 1792),
        new(1.2632, 2304, 1824),
        new(1.29, 2304, 1792),
        new(1.3333, 2432, 1824),
        new(1.38, 2304, 1664),
        new(1.46, 2432, 1664),
        new(1.5, 2496, 1664),
        new(1.67, 2560, 1536),
        new(1.75, 2688, 1536),
        new(1.7778, 2560, 1440),
        new(2.0, 2816, 1408),
        new(2.09, 2944, 1408),
        new(2.4, 3072, 1280),
        new(2.5, 3200, 1280),
        new(2.89, 3328, 1152),
        new(3.0, 3456, 1152),
        new(3.11, 3584, 1152),
        new(3.62, 3712, 1024),
        new(3.75, 3840, 1024),
        new(3.88, 3968, 1024),
        new(4.0, 4096, 1024),
        new(0.2941, 1120, 3808),
        new(0.3043, 1120, 3680),
        new(0.3679, 1248, 3392),
        new(0.3846, 1280, 3328),
        new(0.433, 1344, 3104),
        new(0.4574, 1376, 3008),
        new(0.4681, 1408, 3008),
        new(0.5465, 1504, 2752),
        new(0.6296, 1632, 2592),
        new(0.6582, 1664, 2528),
        new(0.7432, 1760, 2368),
        new(0.8551, 1888, 2208),
        new(0.9692, 2016, 2080),
        new(1.0317, 2080, 2016),
        new(1.1695, 2208, 1888),
        new(1.3455, 2368, 1760),
        new(1.5192, 2528, 1664),
        new(1.5882, 2592, 1632),
        new(1.8298, 2752, 1504),
        new(1.913, 2816, 1472),
        new(2.1364, 3008, 1408),
        new(2.186, 3008, 1376),
        new(2.3095, 3104, 1344),
        new(2.6, 3328, 1280),
        new(2.7179, 3392, 1248),
        new(3.2857, 3680, 1120),
        new(3.4, 3808, 1120),
    ];

}
