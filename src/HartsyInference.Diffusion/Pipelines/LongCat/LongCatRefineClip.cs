using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Pipelines.LongCat;

/// <summary>The pixel preparation of the 720p refinement (<c>generate_refine</c>, meituan-longcat/LongCat-Video @ 58eb336): the
/// output size, and the clip the VAE encodes. The low-resolution frames are resized bilinearly to that size and linearly resampled
/// in time (both with aligned corners), scaled to <c>[-1, 1]</c>, and padded as <see cref="LongCatRefinePlan"/> lays out. The
/// reference does the same arithmetic in BF16 on its card; this is F32.</summary>
public static class LongCatRefineClip
{
    /// <summary>The reference's <c>ASPECT_RATIO_960_F64</c>: the 720p sizes whose sides are multiples of 64, by height over
    /// width, in the table's order.</summary>
    private static readonly (double Ratio, int Height, int Width)[] Buckets =
    [
        (0.22, 448, 2048), (0.29, 512, 1792), (0.36, 576, 1600), (0.45, 640, 1408), (0.55, 704, 1280), (0.63, 768, 1216),
        (0.76, 832, 1088), (0.88, 896, 1024), (1.00, 960, 960), (1.14, 1024, 896), (1.31, 1088, 832), (1.50, 1152, 768),
        (1.58, 1216, 768), (1.82, 1280, 704), (1.91, 1344, 704), (2.20, 1408, 640), (2.30, 1472, 640), (2.67, 1536, 576),
        (2.89, 1664, 576), (3.62, 1856, 512), (3.75, 1920, 512),
    ];

    /// <summary>The refined size for a source of <paramref name="sourceHeight"/> × <paramref name="sourceWidth"/>: the bucket whose
    /// ratio is closest to the source's, the earlier one on a tie.</summary>
    public static (int Height, int Width) Size(int sourceHeight, int sourceWidth)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(sourceHeight, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(sourceWidth, 1);
        double ratio = (double)sourceHeight / sourceWidth;
        (double Ratio, int Height, int Width) best = Buckets[0];
        foreach ((double Ratio, int Height, int Width) bucket in Buckets)
            if (Math.Abs(bucket.Ratio - ratio) < Math.Abs(best.Ratio - ratio))
                best = bucket;
        return (best.Height, best.Width);
    }

    /// <summary>The frames the VAE reads of the padded clip, <c>1 + 4·(latent frames − 1)</c>. Without a condition the padded clip
    /// is three frames longer, and the reference's VAE drops those.</summary>
    public static int EncodedFrames(LongCatRefinePlan plan) => 1 + 4 * (plan.LatentFrames - 1);

    /// <summary>The clip <c>[1, 3, EncodedFrames, height, width]</c> in <c>[-1, 1]</c> the VAE encodes, from RGB24 frames of
    /// <paramref name="sourceHeight"/> × <paramref name="sourceWidth"/>. <paramref name="plan"/> was made for this many
    /// frames. The caller owns it.</summary>
    public static Tensor Build(IBackend backend, IReadOnlyList<byte[]> frames, int sourceHeight, int sourceWidth,
        LongCatRefinePlan plan, int height, int width)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentOutOfRangeException.ThrowIfLessThan(height, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
        if (frames.Count < 1 || (plan.UpsampledFrames != frames.Count && plan.UpsampledFrames != 2 * frames.Count))
            throw new ArgumentException($"The layout upsamples to {plan.UpsampledFrames} frames, which {frames.Count} frames do not "
                + "give as they are or doubled.", nameof(frames));
        long sourceBytes = 3L * sourceHeight * sourceWidth;
        foreach (byte[] frame in frames)
            if (frame.LongLength != sourceBytes)
                throw new ArgumentException($"Every frame must hold {sourceBytes} RGB bytes ({sourceHeight} x {sourceWidth}).",
                    nameof(frames));

        int total = EncodedFrames(plan), plane = checked(height * width);
        Tensor clip = new(new TensorShape([1L, 3, total, height, width]), DType.F32);
        try
        {
            Span<float> output = clip.AsSpan<float>();
            // Two resized source frames are held at a time: output frames read them in order.
            float[]? lowerFrame = null, upperFrame = null;
            int lowerIndex = -1, upperIndex = -1;
            // torch's linear interpolation with aligned corners, its scale and positions in F32.
            float scale = plan.UpsampledFrames > 1 ? (float)(frames.Count - 1) / (plan.UpsampledFrames - 1) : 0f;
            for (int t = 0; t < total; t++)
            {
                int at = Math.Clamp(t - plan.FrontFrames, 0, plan.UpsampledFrames - 1);
                float position = scale * at;
                int lower = (int)position;
                int upper = lower + (lower < frames.Count - 1 ? 1 : 0);
                float upperWeight = Math.Clamp(position - lower, 0f, 1f), lowerWeight = 1f - upperWeight;
                if (lower != lowerIndex)
                {
                    lowerFrame = lower == upperIndex ? upperFrame : Resize(backend, frames[lower], sourceHeight, sourceWidth, height, width);
                    lowerIndex = lower;
                }
                if (upper != upperIndex)
                {
                    upperFrame = upper == lowerIndex ? lowerFrame : Resize(backend, frames[upper], sourceHeight, sourceWidth, height, width);
                    upperIndex = upper;
                }
                for (int c = 0; c < 3; c++)
                {
                    ReadOnlySpan<float> a = lowerFrame.AsSpan(c * plane, plane), b = upperFrame.AsSpan(c * plane, plane);
                    Span<float> o = output.Slice((c * total + t) * plane, plane);
                    for (int i = 0; i < plane; i++)
                        o[i] = (lowerWeight * a[i] + upperWeight * b[i]) * 2f - 1f;
                }
            }
            return clip;
        }
        catch
        {
            clip.Dispose();
            throw;
        }
    }

    /// <summary>One RGB24 frame resized to <c>[3, height, width]</c> in <c>[0, 1]</c>: resized on its 0 to 255 values, then
    /// divided, as the reference orders it.</summary>
    private static float[] Resize(IBackend backend, byte[] rgb, int sourceHeight, int sourceWidth, int height, int width)
    {
        using Tensor source = new(new TensorShape([1L, 3, sourceHeight, sourceWidth]), DType.F32);
        Span<float> planar = source.AsSpan<float>();
        int pixels = sourceHeight * sourceWidth;
        for (int p = 0; p < pixels; p++)
            for (int c = 0; c < 3; c++)
                planar[c * pixels + p] = rgb[3 * p + c];
        using Tensor resized = new(new TensorShape([1L, 3, height, width]), DType.F32);
        backend.InterpolateBilinear2D(resized, source, alignCorners: true);
        float[] values = resized.AsReadOnlySpan<float>().ToArray();
        for (int i = 0; i < values.Length; i++)
            values[i] /= 255f;
        return values;
    }
}
