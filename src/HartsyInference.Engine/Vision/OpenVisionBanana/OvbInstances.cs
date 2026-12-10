// Transcribed and modified from Open Vision Banana @ d457d3f (Apache-2.0); see NOTICE in this folder.
using HartsyInference.Core.Imaging;

namespace HartsyInference.Engine.Vision.OpenVisionBanana;

/// <summary>Open Vision Banana's instance-segmentation post-processing, after the release's evaluator
/// (<c>evaluation/instanceseg/postprocess.py</c> <c>decode_and_refine</c> and <c>decode.py</c> <c>decode_instances</c> @ d457d3f):
/// snap the painted picture to black and the prompted colours at generation size, resize it to the photo by nearest neighbour,
/// cluster it into instances, give unassigned painted pixels to a nearby instance, and refine each instance with OpenCV-exact
/// GrabCut on the photo. Masks are 0/1 planes at the photo's size, in the decoder's order.</summary>
public static class OvbInstances
{
    /// <summary>The whole post-processing of one generated picture. <paramref name="painted"/> is the generation (RGB24,
    /// <paramref name="paintedWidth"/> x <paramref name="paintedHeight"/>), <paramref name="photo"/> the input photo (RGB24) whose
    /// size the masks take; <paramref name="colors"/> are the prompted colours in pool order; <paramref name="seed"/> seeds
    /// GrabCut's random draws like <c>cv2.setRNGSeed</c>.</summary>
    public static List<byte[]> Run(ReadOnlySpan<byte> painted, int paintedWidth, int paintedHeight, ReadOnlySpan<byte> photo, int width,
        int height, IReadOnlyList<(byte R, byte G, byte B)> colors, int seed, OvbInstanceSettings? settings = null)
    {
        settings ??= OvbInstanceSettings.Release;
        settings.Validate();
        CheckRgb(photo, width, height);
        byte[] decodedSource = settings.Snapping ? Snap(painted, paintedWidth, paintedHeight, colors) : painted.ToArray();
        byte[] decodedUp = OvbDecoder.NearestResize(decodedSource, paintedWidth, paintedHeight, width, height);
        List<byte[]> masks = Decode(decodedUp, width, height, settings);
        if (masks.Count == 0)
            return masks;
        if (settings.GapFill)
            masks = FillGaps(OvbDecoder.NearestResize(painted, paintedWidth, paintedHeight, width, height), width, height, masks, settings);
        if (settings.GrabCut)
            masks = RefineGrabCut(photo, width, height, masks, new OpenCvRng(unchecked((ulong)(long)seed)), settings);
        return masks;
    }

    /// <summary>Each pixel becomes the nearest of black and <paramref name="colors"/> by RGB distance (<c>snap_rgb</c>). An exact tie
    /// goes to the earlier target, black first; the release's <c>cKDTree</c> does not follow target order on such ties.</summary>
    public static byte[] Snap(ReadOnlySpan<byte> rgb, int width, int height, IReadOnlyList<(byte R, byte G, byte B)> colors)
    {
        ArgumentNullException.ThrowIfNull(colors);
        CheckRgb(rgb, width, height);
        int targets = colors.Count + 1;
        int[] palette = new int[targets * 3];
        for (int i = 0; i < colors.Count; i++)
            (palette[(i + 1) * 3], palette[(i + 1) * 3 + 1], palette[(i + 1) * 3 + 2]) = (colors[i].R, colors[i].G, colors[i].B);
        byte[] snapped = new byte[rgb.Length];
        for (int p = 0; p < rgb.Length; p += 3)
        {
            int r = rgb[p], g = rgb[p + 1], b = rgb[p + 2];
            int best = 0, bestDistance = int.MaxValue;
            for (int t = 0; t < palette.Length; t += 3)
            {
                int dr = r - palette[t], dg = g - palette[t + 1], db = b - palette[t + 2];
                int d = dr * dr + dg * dg + db * db;
                if (d < bestDistance)
                {
                    bestDistance = d;
                    best = t;
                }
            }
            snapped[p] = (byte)palette[best];
            snapped[p + 1] = (byte)palette[best + 1];
            snapped[p + 2] = (byte)palette[best + 2];
        }
        return snapped;
    }

    /// <summary><c>decode_instances</c> with black as background: foreground pixels (at least tau from black) are binned by
    /// <c>floor(channel / tau)</c>, each bin is split into 8-connected components (bins in ascending order, components in raster
    /// order), components under <c>theta_size</c> of the image or keeping under <c>theta_erosion</c> of their area after a 3x3
    /// erosion are dropped, and components whose mean colours are within tau and whose union box is at most gamma times the
    /// sum of their boxes are merged.</summary>
    public static List<byte[]> Decode(ReadOnlySpan<byte> rgb, int width, int height, OvbInstanceSettings? settings = null)
    {
        settings ??= OvbInstanceSettings.Release;
        settings.Validate();
        CheckRgb(rgb, width, height);
        int n = width * height;
        double tau2 = settings.Tau * settings.Tau, minArea = settings.ThetaSize * height * width, binWidth = Math.Max(1.0, settings.Tau);
        // Bin keys are (q0 * bins + q1) * bins + q2, which sorts like the release's (q0 * 512 + q1) * 512 + q2.
        int bins = (int)Math.Floor(255 / binWidth) + 1;
        int[] keys = new int[n];
        int[] binCounts = new int[bins * bins * bins];
        for (int p = 0; p < n; p++)
        {
            double r = rgb[p * 3], g = rgb[p * 3 + 1], b = rgb[p * 3 + 2];
            if (!(r * r + g * g + b * b >= tau2))
            {
                keys[p] = -1;
                continue;
            }
            int key = ((int)Math.Floor(r / binWidth) * bins + (int)Math.Floor(g / binWidth)) * bins + (int)Math.Floor(b / binWidth);
            keys[p] = key;
            binCounts[key]++;
        }
        double binFloor = Math.Max(1.0, minArea);
        for (int p = 0; p < n; p++)
        {
            if (keys[p] >= 0 && !(binCounts[keys[p]] >= binFloor))
                keys[p] = -1;
        }
        int[] raster = new int[n];
        int count = BinaryMasks.Label(keys, width, height, eightConnected: true, raster);
        if (count == 0)
            return [];

        // The release labels bin by bin in ascending bin order, raster order within a bin.
        int[] componentKey = new int[count + 1];
        for (int p = 0; p < n; p++)
        {
            if (raster[p] != 0)
                componentKey[raster[p]] = keys[p];
        }
        int[] order = new int[count];
        for (int i = 0; i < count; i++)
            order[i] = i + 1;
        Array.Sort(order, (a, b) => componentKey[a] != componentKey[b] ? componentKey[a].CompareTo(componentKey[b]) : a.CompareTo(b));
        int[] relabel = new int[count + 1];
        for (int i = 0; i < count; i++)
            relabel[order[i]] = i + 1;
        int[] labels = raster;
        long[] area = new long[count + 1];
        double[] sums = new double[(count + 1) * 3];
        int[] top = new int[count + 1], bottom = new int[count + 1], left = new int[count + 1], right = new int[count + 1];
        Array.Fill(top, int.MaxValue);
        Array.Fill(left, int.MaxValue);
        Array.Fill(bottom, -1);
        Array.Fill(right, -1);
        for (int p = 0; p < n; p++)
        {
            if (labels[p] == 0)
                continue;
            int l = labels[p] = relabel[labels[p]], y = p / width, x = p - y * width;
            area[l]++;
            sums[l * 3] += rgb[p * 3];
            sums[l * 3 + 1] += rgb[p * 3 + 1];
            sums[l * 3 + 2] += rgb[p * 3 + 2];
            top[l] = Math.Min(top[l], y);
            bottom[l] = Math.Max(bottom[l], y);
            left[l] = Math.Min(left[l], x);
            right[l] = Math.Max(right[l], x);
        }
        long[] interior = new long[count + 1];
        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                int p = y * width + x, l = labels[p];
                if (l != 0 && labels[p - width - 1] == l && labels[p - width] == l && labels[p - width + 1] == l && labels[p - 1] == l
                    && labels[p + 1] == l && labels[p + width - 1] == l && labels[p + width] == l && labels[p + width + 1] == l)
                    interior[l]++;
            }
        }
        List<int> survivors = [];
        for (int l = 1; l <= count; l++)
        {
            if (area[l] >= minArea && area[l] > 0 && interior[l] / (double)area[l] >= settings.ThetaErosion)
                survivors.Add(l);
        }
        if (survivors.Count == 0)
            return [];

        Dictionary<int, int> parent = [];
        foreach (int l in survivors)
            parent[l] = l;
        for (int i = 0; i < survivors.Count; i++)
        {
            int a = survivors[i];
            for (int j = i + 1; j < survivors.Count; j++)
            {
                int b = survivors[j];
                double d0 = sums[a * 3] / area[a] - sums[b * 3] / area[b];
                double d1 = sums[a * 3 + 1] / area[a] - sums[b * 3 + 1] / area[b];
                double d2 = sums[a * 3 + 2] / area[a] - sums[b * 3 + 2] / area[b];
                if (d0 * d0 + d1 * d1 + d2 * d2 > tau2)
                    continue;
                long union = (long)(Math.Max(bottom[a], bottom[b]) - Math.Min(top[a], top[b]) + 1)
                    * (Math.Max(right[a], right[b]) - Math.Min(left[a], left[b]) + 1);
                if (union <= settings.Gamma * (BoxArea(a) + BoxArea(b)))
                {
                    int rootB = Find(b);
                    parent[Find(a)] = rootB;
                }
            }
        }
        // Groups in the order of their first surviving component, as the release's dict keeps them.
        Dictionary<int, int> groupOf = [];
        int[] maskOf = new int[count + 1];
        Array.Fill(maskOf, -1);
        foreach (int l in survivors)
        {
            int root = Find(l);
            if (!groupOf.TryGetValue(root, out int group))
                groupOf[root] = group = groupOf.Count;
            maskOf[l] = group;
        }
        List<byte[]> masks = new(groupOf.Count);
        for (int g = 0; g < groupOf.Count; g++)
            masks.Add(new byte[n]);
        for (int p = 0; p < n; p++)
        {
            int l = labels[p];
            if (l != 0 && maskOf[l] >= 0)
                masks[maskOf[l]][p] = 1;
        }
        return masks;

        long BoxArea(int l) => (long)(bottom[l] - top[l] + 1) * (right[l] - left[l] + 1);

        int Find(int x)
        {
            while (parent[x] != x)
            {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }
    }

    /// <summary><c>fill_gaps</c>: a pixel no instance holds but whose unsnapped colour is at least the threshold from black joins
    /// the instance of its nearest instance pixel (scipy's feature transform, ties included) when that pixel is within the
    /// radius. <paramref name="raw"/> is the unsnapped picture at the photo's size.</summary>
    public static List<byte[]> FillGaps(ReadOnlySpan<byte> raw, int width, int height, IReadOnlyList<byte[]> masks,
        OvbInstanceSettings? settings = null)
    {
        ArgumentNullException.ThrowIfNull(masks);
        settings ??= OvbInstanceSettings.Release;
        settings.Validate();
        CheckRgb(raw, width, height);
        int n = width * height;
        if (masks.Count == 0)
            return [];
        int[] labels = new int[n];
        for (int i = 0; i < masks.Count; i++)
        {
            byte[] mask = masks[i];
            if (mask.Length != n)
                throw new ArgumentException($"Mask {i} is not {width}x{height}.", nameof(masks));
            for (int p = 0; p < n; p++)
            {
                if (mask[p] != 0)
                    labels[p] = i + 1;
            }
        }
        byte[] features = new byte[n];
        for (int p = 0; p < n; p++)
            features[p] = labels[p] != 0 ? (byte)1 : (byte)0;
        int[] rows = new int[n], columns = new int[n];
        BinaryMasks.NearestFeature(features, width, height, rows, columns);
        double threshold2 = settings.GapFillThreshold * settings.GapFillThreshold;
        int[] filled = (int[])labels.Clone();
        for (int p = 0; p < n; p++)
        {
            if (labels[p] != 0 || rows[p] < 0)
                continue;
            double r = raw[p * 3], g = raw[p * 3 + 1], b = raw[p * 3 + 2];
            if (!(r * r + g * g + b * b >= threshold2))
                continue;
            int y = p / width, x = p - y * width;
            double dy = rows[p] - y, dx = columns[p] - x;
            if (Math.Sqrt(dy * dy + dx * dx) <= settings.GapFillRadius)
                filled[p] = labels[rows[p] * width + columns[p]];
        }
        List<byte[]> result = new(masks.Count);
        for (int i = 0; i < masks.Count; i++)
        {
            byte[] mask = new byte[n];
            for (int p = 0; p < n; p++)
                mask[p] = filled[p] == i + 1 ? (byte)1 : (byte)0;
            result.Add(mask);
        }
        return result;
    }

    /// <summary><c>refine_grabcut</c> with the fixed band: per instance, a crop around its box, a trimap (outside a dilation by the
    /// ring certain background, the ring probable background, the mask probable foreground, an erosion by the radius certain
    /// foreground) and <see cref="OpenCvGrabCut"/> on the photo in BGR. An instance keeps its input mask when it is empty, has
    /// no certain core, its crop is under 64 pixels, GrabCut fails, or the result keeps under the minimum area ratio.
    /// <paramref name="rng"/> carries over from instance to instance, as OpenCV's thread RNG does.</summary>
    public static List<byte[]> RefineGrabCut(ReadOnlySpan<byte> photo, int width, int height, IReadOnlyList<byte[]> masks, OpenCvRng rng,
        OvbInstanceSettings? settings = null)
    {
        ArgumentNullException.ThrowIfNull(masks);
        ArgumentNullException.ThrowIfNull(rng);
        settings ??= OvbInstanceSettings.Release;
        settings.Validate();
        CheckRgb(photo, width, height);
        List<byte[]> output = new(masks.Count);
        foreach (byte[] mask in masks)
        {
            byte[]? refined = RefineOne(photo, width, height, mask, rng, settings);
            output.Add(refined ?? mask);
        }
        return output;
    }

    /// <summary>The trimap <c>refine_grabcut</c> builds for one instance and its crop <c>(y0, y1, x0, x1)</c>, or null when the
    /// release keeps the mask without calling GrabCut.</summary>
    public static (byte[] Trimap, int Y0, int Y1, int X0, int X1)? Trimap(ReadOnlySpan<byte> mask, int width, int height,
        OvbInstanceSettings? settings = null)
    {
        settings ??= OvbInstanceSettings.Release;
        settings.Validate();
        if (mask.Length != width * height)
            throw new ArgumentException($"The mask is not {width}x{height}.", nameof(mask));
        int area = 0, yMin = int.MaxValue, yMax = -1, xMin = int.MaxValue, xMax = -1;
        for (int p = 0; p < mask.Length; p++)
        {
            if (mask[p] == 0)
                continue;
            area++;
            int y = p / width, x = p - y * width;
            yMin = Math.Min(yMin, y);
            yMax = Math.Max(yMax, y);
            xMin = Math.Min(xMin, x);
            xMax = Math.Max(xMax, x);
        }
        if (area == 0)
            return null;
        int radius = settings.GrabCutRadius;
        int ring = Math.Max(1, (int)Math.Round(radius * settings.GrabCutRingScale, MidpointRounding.ToEven));
        int margin = settings.GrabCutCropMargin * Math.Max(radius, ring);
        int y0 = Math.Max(0, yMin - margin), y1 = Math.Min(height, yMax + margin + 1);
        int x0 = Math.Max(0, xMin - margin), x1 = Math.Min(width, xMax + margin + 1);
        int cw = x1 - x0, ch = y1 - y0;
        byte[] sub = new byte[cw * ch];
        for (int y = 0; y < ch; y++)
            mask.Slice((y + y0) * width + x0, cw).CopyTo(sub.AsSpan(y * cw, cw));
        for (int i = 0; i < sub.Length; i++)
            sub[i] = sub[i] != 0 ? (byte)1 : (byte)0;
        byte[] dilated = new byte[sub.Length], eroded = new byte[sub.Length], trimap = new byte[sub.Length];
        BinaryMasks.Dilate(sub, cw, ch, ring, dilated);
        BinaryMasks.Erode(sub, cw, ch, radius, outsideIsSet: true, eroded);
        bool anyCore = false;
        for (int i = 0; i < sub.Length; i++)
        {
            trimap[i] = eroded[i] != 0 ? OpenCvGrabCut.Foreground
                : sub[i] != 0 ? OpenCvGrabCut.ProbableForeground
                : dilated[i] != 0 ? OpenCvGrabCut.ProbableBackground
                : OpenCvGrabCut.Background;
            anyCore |= eroded[i] != 0;
        }
        if (!anyCore || sub.Length < 64)
            return null;
        return (trimap, y0, y1, x0, x1);
    }

    private static byte[]? RefineOne(ReadOnlySpan<byte> photo, int width, int height, byte[] mask, OpenCvRng rng, OvbInstanceSettings settings)
    {
        if (Trimap(mask, width, height, settings) is not { } t)
            return null;
        int cw = t.X1 - t.X0, ch = t.Y1 - t.Y0;
        byte[] bgr = new byte[cw * ch * 3];
        for (int y = 0; y < ch; y++)
        {
            int source = ((y + t.Y0) * width + t.X0) * 3, target = y * cw * 3;
            for (int x = 0; x < cw; x++, source += 3, target += 3)
            {
                bgr[target] = photo[source + 2];
                bgr[target + 1] = photo[source + 1];
                bgr[target + 2] = photo[source];
            }
        }
        byte[] gc = t.Trimap;
        if (!OpenCvGrabCut.Segment(bgr, cw, ch, gc, settings.GrabCutIterations, rng))
            return null;
        int area = 0, kept = 0;
        foreach (byte value in mask)
            area += value != 0 ? 1 : 0;
        byte[] refined = new byte[mask.Length];
        for (int y = 0; y < ch; y++)
        {
            for (int x = 0; x < cw; x++)
            {
                byte value = gc[y * cw + x];
                if (value is OpenCvGrabCut.Foreground or OpenCvGrabCut.ProbableForeground)
                {
                    refined[(y + t.Y0) * width + x + t.X0] = 1;
                    kept++;
                }
            }
        }
        return kept >= settings.GrabCutMinAreaRatio * area ? refined : null;
    }

    private static void CheckRgb(ReadOnlySpan<byte> rgb, int width, int height)
    {
        if (width < 1 || height < 1)
            throw new ArgumentOutOfRangeException(nameof(width), $"An image is at least 1x1; got {width}x{height}.");
        if (rgb.Length != (long)width * height * 3)
            throw new ArgumentException($"The {rgb.Length} bytes are not {width}x{height} RGB24.", nameof(rgb));
    }
}
