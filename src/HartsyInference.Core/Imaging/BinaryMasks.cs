// Transcribed and modified in part from SciPy 1.15.3 (BSD-3) and OpenCV 4.10.0 (Apache-2.0); see NOTICE in this folder.
namespace HartsyInference.Core.Imaging;

/// <summary>Binary-mask operators on row-major <c>height x width</c> planes (non-zero is set): square erosion and dilation with
/// a chosen outside, connected-component labelling in raster order, and scipy's exact Euclidean feature transform. Each
/// documents the library behaviour it reproduces, because the borders and tie rules differ between OpenCV and scipy.</summary>
public static class BinaryMasks
{
    /// <summary>Dilation by a <c>(2 radius + 1)</c> square. Pixels outside the image never set a pixel, which is both OpenCV's
    /// default border for <c>cv2.dilate</c> (k iterations of a 3x3 ones kernel equal radius k) and scipy's zero outside.</summary>
    public static void Dilate(ReadOnlySpan<byte> mask, int width, int height, int radius, Span<byte> result) =>
        Window(mask, width, height, radius, result, any: true);

    /// <summary>Erosion by a <c>(2 radius + 1)</c> square. With <paramref name="outsideIsSet"/> pixels outside the image count as
    /// set, which is OpenCV's default border for <c>cv2.erode</c> (the edge does not erode); without it they count as clear, which
    /// is scipy's <c>binary_erosion</c> default (<c>border_value=0</c>).</summary>
    public static void Erode(ReadOnlySpan<byte> mask, int width, int height, int radius, bool outsideIsSet, Span<byte> result)
    {
        Window(mask, width, height, radius, result, any: false);
        if (outsideIsSet || radius == 0)
            return;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (y < radius || y >= height - radius || x < radius || x >= width - radius)
                    result[y * width + x] = 0;
            }
        }
    }

    /// <summary>Labels the connected components of pixels that share a key (a negative key is background), 1-based and numbered
    /// in the raster order of each component's first pixel, which is the order <c>scipy.ndimage.label</c> returns for one key.
    /// Returns the component count.</summary>
    public static int Label(ReadOnlySpan<int> keys, int width, int height, bool eightConnected, Span<int> labels)
    {
        Check(keys.Length, width, height);
        if (labels.Length != keys.Length)
            throw new ArgumentException("One label per pixel.", nameof(labels));
        labels.Clear();
        int count = 0;
        int[] stack = new int[keys.Length];
        for (int start = 0; start < keys.Length; start++)
        {
            if (keys[start] < 0 || labels[start] != 0)
                continue;
            int key = keys[start], top = 0;
            labels[start] = ++count;
            stack[top++] = start;
            while (top > 0)
            {
                int p = stack[--top], y = p / width, x = p - y * width;
                for (int dy = -1; dy <= 1; dy++)
                {
                    int ny = y + dy;
                    if ((uint)ny >= (uint)height)
                        continue;
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int nx = x + dx;
                        if ((uint)nx >= (uint)width || (dx == 0 && dy == 0) || (!eightConnected && dx != 0 && dy != 0))
                            continue;
                        int q = ny * width + nx;
                        if (labels[q] == 0 && keys[q] == key)
                        {
                            labels[q] = count;
                            stack[top++] = q;
                        }
                    }
                }
            }
        }
        return count;
    }

    /// <summary>For every pixel, the row and column of the nearest set pixel of <paramref name="features"/> by Euclidean distance,
    /// as <c>scipy.ndimage.distance_transform_edt(features == 0, return_indices=True)</c> returns them: Maurer's separable Voronoi
    /// pass over columns then rows, transcribed from scipy's <c>ni_morphology.c</c> (1.15.3) with its tie rules (an equally near
    /// feature earlier along the scanned axis wins). Without any feature every index is -1.</summary>
    public static void NearestFeature(ReadOnlySpan<byte> features, int width, int height, Span<int> rows, Span<int> columns)
    {
        Check(features.Length, width, height);
        if (rows.Length != features.Length || columns.Length != features.Length)
            throw new ArgumentException("One index per pixel.");
        int longest = Math.Max(width, height);
        int[] f0 = new int[longest], f1 = new int[longest], g = new int[longest], keep0 = new int[longest], keep1 = new int[longest];
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                bool set = features[y * width + x] != 0;
                f0[y] = set ? y : -1;
                f1[y] = set ? x : -1;
            }
            bool any = Voronoi(height, 0, x, f0, f1, g, keep0, keep1);
            for (int y = 0; y < height; y++)
            {
                rows[y * width + x] = any ? f0[y] : -1;
                columns[y * width + x] = any ? f1[y] : -1;
            }
        }
        for (int y = 0; y < height; y++)
        {
            int row = y * width;
            for (int x = 0; x < width; x++)
            {
                f0[x] = rows[row + x];
                f1[x] = columns[row + x];
            }
            if (!Voronoi(width, 1, y, f0, f1, g, keep0, keep1))
                continue;
            for (int x = 0; x < width; x++)
            {
                rows[row + x] = f0[x];
                columns[row + x] = f1[x];
            }
        }
    }

    /// <summary>scipy's <c>_VoronoiFT</c> for rank 2 along axis <paramref name="d"/>: entries with <c>f0 &lt; 0</c> are not
    /// features; on return every entry holds its nearest feature. False (and nothing written) when the line has no feature.</summary>
    private static bool Voronoi(int length, int d, int otherCoordinate, int[] f0, int[] f1, int[] g, int[] keep0, int[] keep1)
    {
        int l = -1;
        for (int ii = 0; ii < length; ii++)
        {
            if (f0[ii] < 0)
                continue;
            double fd = d == 0 ? f0[ii] : f1[ii];
            double tw = (d == 0 ? f1[ii] : f0[ii]) - otherCoordinate;
            double wR = tw * tw;
            while (l >= 1)
            {
                int idx1 = g[l], idx2 = g[l - 1];
                double f1d = d == 0 ? f0[idx1] : f1[idx1];
                double a = f1d - (d == 0 ? f0[idx2] : f1[idx2]);
                double b = fd - f1d;
                double c = a + b;
                double tu = (d == 0 ? f1[idx2] : f0[idx2]) - otherCoordinate;
                double tv = (d == 0 ? f1[idx1] : f0[idx1]) - otherCoordinate;
                double uR = tu * tu, vR = tv * tv;
                if (c * vR - b * uR - a * wR - a * b * c <= 0.0)
                    break;
                --l;
            }
            g[++l] = ii;
        }
        int maxl = l;
        if (maxl < 0)
            return false;
        // The second loop overwrites the line while it reads the kept features, so it reads copies of them.
        for (int i = 0; i <= maxl; i++)
        {
            keep0[i] = f0[g[i]];
            keep1[i] = f1[g[i]];
        }
        l = 0;
        for (int ii = 0; ii < length; ii++)
        {
            double delta1 = Delta(keep0[l], keep1[l], ii, d, otherCoordinate);
            while (l < maxl)
            {
                double delta2 = Delta(keep0[l + 1], keep1[l + 1], ii, d, otherCoordinate);
                if (delta1 <= delta2)
                    break;
                delta1 = delta2;
                ++l;
            }
            f0[ii] = keep0[l];
            f1[ii] = keep1[l];
        }
        return true;
    }

    private static double Delta(int r, int c, int ii, int d, int otherCoordinate)
    {
        double t0 = d == 0 ? r - ii : r - otherCoordinate;
        double t1 = d == 1 ? c - ii : c - otherCoordinate;
        return t0 * t0 + t1 * t1;
    }

    private static void Window(ReadOnlySpan<byte> mask, int width, int height, int radius, Span<byte> result, bool any)
    {
        Check(mask.Length, width, height);
        if (result.Length != mask.Length)
            throw new ArgumentException("The result must match the mask.", nameof(result));
        ArgumentOutOfRangeException.ThrowIfNegative(radius);
        // Separable: a square window's any/all is the column window's any/all of the row windows' results.
        int[] prefix = new int[Math.Max(width, height) + 1];
        byte[] rowPass = new byte[mask.Length];
        for (int y = 0; y < height; y++)
        {
            int row = y * width;
            for (int x = 0; x < width; x++)
                prefix[x + 1] = prefix[x] + (mask[row + x] != 0 ? 1 : 0);
            for (int x = 0; x < width; x++)
            {
                int lo = Math.Max(0, x - radius), hi = Math.Min(width, x + radius + 1), set = prefix[hi] - prefix[lo];
                rowPass[row + x] = (any ? set > 0 : set == hi - lo) ? (byte)1 : (byte)0;
            }
        }
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
                prefix[y + 1] = prefix[y] + rowPass[y * width + x];
            for (int y = 0; y < height; y++)
            {
                int lo = Math.Max(0, y - radius), hi = Math.Min(height, y + radius + 1), set = prefix[hi] - prefix[lo];
                result[y * width + x] = (any ? set > 0 : set == hi - lo) ? (byte)1 : (byte)0;
            }
        }
    }

    private static void Check(int length, int width, int height)
    {
        if (width < 1 || height < 1 || length != (long)width * height)
            throw new ArgumentException($"{length} pixels are not a {width}x{height} plane.");
    }
}
