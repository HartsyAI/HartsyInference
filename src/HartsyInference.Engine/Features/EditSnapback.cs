using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Vision.OpenVisionBanana;

namespace HartsyInference.Engine.Features;

/// <summary>Restores the pixels an edit did not change from the image it edited, as Ideogram 4.6's reference does
/// (<c>snapback.py</c>, <c>diff_snapback</c>): the blurred mean RGB difference picks the changed area, a feathered distance to it blends
/// the edit into the source, and the edit's colours are shifted to match the source just outside the changed area.</summary>
/// <remarks>The blur, the 5x5 chamfer distance and the elliptic ring follow OpenCV's definitions. Two things differ from the reference:
/// the CIELAB conversion is the closed form where OpenCV interpolates a table, and the result is rounded where the reference truncates,
/// which lowers blended pixels by up to one level.</remarks>
public static class EditSnapback
{
    private const int DistanceShift = 16;
    private const int MinRingPixels = 50;

    /// <summary>Mean absolute RGB difference (0-255), after blurring, from which a pixel counts as changed.</summary>
    public const float ChangeThreshold = 15f;

    /// <summary>Gaussian sigma of the difference before the threshold, in pixels.</summary>
    public const float BlurSigma = 8f;

    /// <summary>Width in pixels of the blend from the changed area to the source.</summary>
    public const float Feather = 60f;

    /// <summary>Blends <paramref name="edited"/> back into <paramref name="source"/>; both must have the same size. Pixels farther than
    /// <see cref="Feather"/> from any change are the source's bytes.</summary>
    public static ImageData Apply(ImageData edited, ImageData source)
    {
        ArgumentNullException.ThrowIfNull(edited);
        ArgumentNullException.ThrowIfNull(source);
        int width = edited.Width, height = edited.Height;
        if (source.Width != width || source.Height != height)
            throw new ArgumentException($"Snapback needs equal sizes; the edit is {width}x{height}, the source {source.Width}x{source.Height}.");

        bool[] changed = ChangedArea(edited.Rgb, source.Rgb, width, height);
        float[] distance = ChamferDistance(changed, width, height);
        (double L, double A, double B)? shift = ShadeShift(edited.Rgb, source.Rgb, changed, width, height);
        byte[] result = new byte[source.Rgb.Length];
        Parallel.For(0, height, y =>
        {
            Span<double> lab = stackalloc double[3];
            Span<double> rgb = stackalloc double[3];
            for (int i = y * width; i < (y + 1) * width; i++)
            {
                float weight = Math.Clamp(1f - distance[i] / Feather, 0f, 1f);
                weight = weight * weight * (3f - 2f * weight);
                int p = i * 3;
                if (weight == 0f)
                {
                    result[p] = source.Rgb[p];
                    result[p + 1] = source.Rgb[p + 1];
                    result[p + 2] = source.Rgb[p + 2];
                    continue;
                }
                rgb[0] = edited.Rgb[p];
                rgb[1] = edited.Rgb[p + 1];
                rgb[2] = edited.Rgb[p + 2];
                if (shift is { } offset)
                {
                    OvbLegend.SrgbToLab(edited.Rgb[p], edited.Rgb[p + 1], edited.Rgb[p + 2], lab);
                    LabToSrgb(lab[0] + offset.L, lab[1] + offset.A, lab[2] + offset.B, rgb);
                }
                for (int c = 0; c < 3; c++)
                    result[p + c] = (byte)Math.Clamp(Math.Round(source.Rgb[p + c] * (1.0 - weight) + rgb[c] * weight), 0.0, 255.0);
            }
        });
        return new ImageData { Rgb = result, Width = width, Height = height };
    }

    /// <summary>Pixels whose blurred mean absolute RGB difference reaches <see cref="ChangeThreshold"/>.</summary>
    internal static bool[] ChangedArea(byte[] edited, byte[] source, int width, int height)
    {
        float[] difference = new float[width * height];
        for (int i = 0, p = 0; i < difference.Length; i++, p += 3)
        {
            difference[i] = (Math.Abs(edited[p] - source[p]) + Math.Abs(edited[p + 1] - source[p + 1])
                + Math.Abs(edited[p + 2] - source[p + 2])) / 3f;
        }
        Blur(difference, width, height);
        return Array.ConvertAll(difference, d => d >= ChangeThreshold);
    }

    /// <summary>Separable Gaussian with OpenCV's kernel size for a float image (<c>8σ + 1</c>, odd) and its reflect-101 border.</summary>
    private static void Blur(float[] values, int width, int height)
    {
        int radius = ((int)Math.Round(BlurSigma * 8 + 1) | 1) / 2;
        float[] kernel = new float[2 * radius + 1];
        double sum = 0;
        for (int i = -radius; i <= radius; i++) sum += Math.Exp(-i * i / (2.0 * BlurSigma * BlurSigma));
        for (int i = -radius; i <= radius; i++) kernel[i + radius] = (float)(Math.Exp(-i * i / (2.0 * BlurSigma * BlurSigma)) / sum);

        float[] rows = new float[values.Length];
        Parallel.For(0, height, y =>
        {
            for (int x = 0; x < width; x++)
            {
                float acc = 0f;
                for (int k = -radius; k <= radius; k++) acc += kernel[k + radius] * values[y * width + Reflect(x + k, width)];
                rows[y * width + x] = acc;
            }
        });
        Parallel.For(0, height, y =>
        {
            Span<float> line = values.AsSpan(y * width, width);
            line.Clear();
            for (int k = -radius; k <= radius; k++)
            {
                ReadOnlySpan<float> from = rows.AsSpan(Reflect(y + k, height) * width, width);
                for (int x = 0; x < width; x++) line[x] += kernel[k + radius] * from[x];
            }
        });
    }

    private static int Reflect(int index, int length)
    {
        if (length == 1) return 0;
        while (index < 0 || index >= length) index = index < 0 ? -index : 2 * (length - 1) - index;
        return index;
    }

    /// <summary>Distance to the nearest set pixel by OpenCV's two-pass 5x5 chamfer (steps 1, 1.4 and 2.1969, in 16-bit fixed point);
    /// very large everywhere when none is set.</summary>
    internal static float[] ChamferDistance(bool[] set, int width, int height)
    {
        const int straight = 1 << DistanceShift, far = int.MaxValue / 4, border = 2;
        int diagonal = (int)Math.Round(1.4 * straight), knight = (int)Math.Round(2.1969 * straight);
        int step = width + 2 * border;
        int[] d = new int[step * (height + 2 * border)];
        Array.Fill(d, far);
        for (int y = 0; y < height; y++)
        {
            int at = (y + border) * step + border;
            for (int x = 0; x < width; x++, at++)
            {
                if (set[y * width + x])
                {
                    d[at] = 0;
                    continue;
                }
                int best = Math.Min(d[at - 1], d[at - step]) + straight;
                best = Math.Min(best, Math.Min(d[at - step - 1], d[at - step + 1]) + diagonal);
                best = Math.Min(best, Math.Min(Math.Min(d[at - 2 * step - 1], d[at - 2 * step + 1]), Math.Min(d[at - step - 2], d[at - step + 2])) + knight);
                d[at] = Math.Min(best, far);
            }
        }
        float[] distance = new float[width * height];
        for (int y = height - 1; y >= 0; y--)
        {
            int at = (y + border) * step + border + width - 1;
            for (int x = width - 1; x >= 0; x--, at--)
            {
                int best = d[at];
                if (best > straight)
                {
                    best = Math.Min(best, Math.Min(d[at + 1], d[at + step]) + straight);
                    best = Math.Min(best, Math.Min(d[at + step + 1], d[at + step - 1]) + diagonal);
                    best = Math.Min(best, Math.Min(Math.Min(d[at + 2 * step + 1], d[at + 2 * step - 1]), Math.Min(d[at + step + 2], d[at + step - 2])) + knight);
                    d[at] = best;
                }
                distance[y * width + x] = best / (float)straight;
            }
        }
        return distance;
    }

    /// <summary>The mean CIELAB offset from the edit to the source over the ring just outside the changed area, or null when the ring is
    /// too small to measure.</summary>
    private static (double L, double A, double B)? ShadeShift(byte[] edited, byte[] source, bool[] changed, int width, int height)
    {
        bool[] dilated = DilateByDisc(changed, width, height, (int)Math.Round(Feather));
        double l = 0, a = 0, b = 0;
        long count = 0;
        Span<double> from = stackalloc double[3];
        Span<double> to = stackalloc double[3];
        for (int i = 0; i < changed.Length; i++)
        {
            if (!dilated[i] || changed[i])
                continue;
            int p = i * 3;
            OvbLegend.SrgbToLab(edited[p], edited[p + 1], edited[p + 2], from);
            OvbLegend.SrgbToLab(source[p], source[p + 1], source[p + 2], to);
            l += to[0] - from[0];
            a += to[1] - from[1];
            b += to[2] - from[2];
            count++;
        }
        return count > MinRingPixels ? (l / count, a / count, b / count) : null;
    }

    /// <summary>Dilation by OpenCV's elliptic element of side <c>2·radius + 1</c>: a pixel is set when a set pixel lies <c>dy</c> rows away
    /// within <c>round(√(radius² − dy²))</c> columns.</summary>
    internal static bool[] DilateByDisc(bool[] set, int width, int height, int radius)
    {
        int[] reach = new int[2 * radius + 1];
        for (int dy = -radius; dy <= radius; dy++) reach[dy + radius] = (int)Math.Round(Math.Sqrt(radius * radius - dy * dy));
        // Columns to the nearest set pixel of the same row, capped past the radius.
        ushort far = (ushort)(radius + 1);
        ushort[] nearest = new ushort[set.Length];
        Parallel.For(0, height, y =>
        {
            int gap = far;
            for (int x = 0; x < width; x++)
            {
                gap = set[y * width + x] ? 0 : Math.Min(gap + 1, far);
                nearest[y * width + x] = (ushort)gap;
            }
            gap = far;
            for (int x = width - 1; x >= 0; x--)
            {
                gap = set[y * width + x] ? 0 : Math.Min(gap + 1, far);
                if (gap < nearest[y * width + x]) nearest[y * width + x] = (ushort)gap;
            }
        });
        bool[] dilated = new bool[set.Length];
        Parallel.For(0, height, y =>
        {
            for (int dy = Math.Max(-radius, -y); dy <= Math.Min(radius, height - 1 - y); dy++)
            {
                int limit = reach[dy + radius];
                for (int x = 0; x < width; x++)
                    dilated[y * width + x] |= nearest[(y + dy) * width + x] <= limit;
            }
        });
        return dilated;
    }

    /// <summary>CIELAB (D65) to sRGB levels 0-255, clamped and rounded: the inverse of <see cref="OvbLegend.SrgbToLab"/>.</summary>
    private static void LabToSrgb(double l, double a, double b, Span<double> rgb)
    {
        const double delta = 6.0 / 29.0, kappa = 24389.0 / 27.0;
        static double Cube(double t) => t > delta ? t * t * t : (116.0 * t - 16.0) / kappa;
        static double Encode(double c)
        {
            double v = c > 0.0031308 ? 1.055 * Math.Pow(c, 1.0 / 2.4) - 0.055 : 12.92 * c;
            return Math.Round(Math.Clamp(v, 0.0, 1.0) * 255.0);
        }
        double fy = (l + 16.0) / 116.0;
        double x = Cube(fy + a / 500.0) * 0.95047, y = Cube(fy), z = Cube(fy - b / 200.0) * 1.08883;
        rgb[0] = Encode(3.2404542 * x - 1.5371385 * y - 0.4985314 * z);
        rgb[1] = Encode(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z);
        rgb[2] = Encode(0.0556434 * x - 0.2040259 * y + 1.0572252 * z);
    }
}
