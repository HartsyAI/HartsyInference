using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Vision.Codec;

namespace HartsyInference.Engine.Features;

/// <summary>Host-image-library-free raster helpers the feature resolvers share: bicubic resize of an <see cref="ImageData"/>, grayscale extraction for masks, separable dilation/blur, and the RGB→tensor packings the diffusion pipelines expect. Replaces the SwarmUI extension's ImageSharp calls with the engine's own <see cref="Resample"/> kernel (Keys bicubic, <c>a = -0.5</c>, antialiased — the PIL/torch convention).</summary>
public static class FeatureImaging
{
    /// <summary>Bicubic-resizes an image to interleaved HWC RGB24 at the target size; a same-size image is copied verbatim.</summary>
    public static byte[] ResizeRgb24(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        }
        long expected = (long)image.Width * image.Height * 3;
        if (image.Rgb.LongLength < expected)
        {
            throw new InvalidOperationException($"Image has {image.Rgb.LongLength} bytes, expected {expected} for {image.Width}x{image.Height} RGB24.");
        }
        if (image.Width == width && image.Height == height)
        {
            byte[] copy = new byte[expected];
            Array.Copy(image.Rgb, copy, expected);
            return copy;
        }
        float[] resized = new float[(long)width * height * 3];
        Resample.BicubicHwc8(image.Rgb, image.Width, image.Height, 3, resized, width, height, a: -0.5f, antialias: true);
        byte[] dst = new byte[resized.Length];
        for (int i = 0; i < resized.Length; i++)
        {
            dst[i] = (byte)Math.Clamp(MathF.Round(resized[i]), 0f, 255f);
        }
        return dst;
    }

    /// <summary>Resizes RGB24 with the PIL Lanczos filter used by ComfyUI's <c>common_upscale(..., "lanczos", "disabled")</c>.
    /// This is intentionally separate from the engine-wide bicubic default because reference adapters can be trained against a
    /// particular pixel preprocessing path.</summary>
    public static byte[] ResizeRgb24Lanczos(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        long expected = (long)image.Width * image.Height * 3;
        if (image.Rgb.LongLength < expected)
            throw new InvalidOperationException($"Image has {image.Rgb.LongLength} bytes, expected {expected} for {image.Width}x{image.Height} RGB24.");
        if (image.Width == width && image.Height == height)
        {
            byte[] copy = new byte[expected];
            Array.Copy(image.Rgb, copy, expected);
            return copy;
        }
        float[] resized = new float[(long)width * height * 3];
        Resample.LanczosHwc8(image.Rgb, image.Width, image.Height, 3, resized, width, height);
        byte[] dst = new byte[resized.Length];
        for (int i = 0; i < resized.Length; i++)
            dst[i] = (byte)Math.Clamp(MathF.Round(resized[i]), 0f, 255f);
        return dst;
    }

    /// <summary>Resizes RGB24 like diffusers' <c>VaeImageProcessor</c> with <c>resize_mode="crop"</c>, the init-image preparation of the LongCat
    /// avatar reference (<c>pipeline_longcat_video_avatar.py</c> <c>preprocess</c> at line 1148, <c>resize_mode</c> default "crop" at line 1012): the
    /// image is scaled by the larger of the two factors (integer floor arithmetic in <c>_resize_and_crop</c>, diffusers image_processor.py 435-466),
    /// Lanczos-resampled, and centre-cropped to the target size. Unlike <see cref="CoverCrop"/>, this keeps the reference's filter and arithmetic.</summary>
    public static byte[] ResizeCropRgb24Lanczos(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        double ratio = width / (double)height;
        double sourceRatio = image.Width / (double)image.Height;
        int sourceW = ratio > sourceRatio ? width : (int)((long)image.Width * height / image.Height);
        int sourceH = ratio <= sourceRatio ? height : (int)((long)image.Height * width / image.Width);
        byte[] resized = ResizeRgb24Lanczos(image, sourceW, sourceH);
        // The reference pastes the scaled image at (w//2 - sw//2, h//2 - sh//2) on a blank canvas; the part outside the canvas is cropped away.
        int left = width / 2 - sourceW / 2, top = height / 2 - sourceH / 2;
        byte[] dst = new byte[(long)width * height * 3];
        for (int y = 0; y < height; y++)
        {
            int sy = y - top;
            if (sy < 0 || sy >= sourceH) continue;
            for (int x = 0; x < width; x++)
            {
                int sx = x - left;
                if (sx < 0 || sx >= sourceW) continue;
                Array.Copy(resized, ((long)sy * sourceW + sx) * 3, dst, ((long)y * width + x) * 3, 3);
            }
        }
        return dst;
    }

    /// <summary>Bria's diffusers <c>BriaFibo2ImageProcessor._resize_and_crop</c>: the image scaled by <c>max(height / h, width / w)</c> to
    /// <c>ceil</c>-rounded sizes with PIL's LANCZOS (<see cref="Resample.LanczosPil8"/>, byte-equal to Pillow), then the centre cropped with floor-halved
    /// offsets. A same-size image is returned unchanged.</summary>
    public static ImageData CoverCropLanczosPil(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Crop size must be positive; got {width}x{height}.");
        if (image.Width == width && image.Height == height)
            return image;
        double scale = Math.Max(height / (double)image.Height, width / (double)image.Width);
        int scaledW = (int)Math.Ceiling(image.Width * scale), scaledH = (int)Math.Ceiling(image.Height * scale);
        byte[] scaled = ResizeRgb24LanczosPil(image, scaledW, scaledH).Rgb;
        int left = (scaledW - width) / 2, top = (scaledH - height) / 2;
        byte[] cropped = new byte[(long)width * height * 3];
        for (int row = 0; row < height; row++)
            Buffer.BlockCopy(scaled, ((top + row) * scaledW + left) * 3, cropped, row * width * 3, width * 3);
        return new ImageData { Rgb = cropped, Width = width, Height = height };
    }

    /// <summary>Resizes RGB24 with PIL's LANCZOS (<see cref="Resample.LanczosPil8"/>, byte-equal to Pillow); a same-size image is returned unchanged.</summary>
    public static ImageData ResizeRgb24LanczosPil(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        if (image.Width == width && image.Height == height)
            return image;
        byte[] resized = new byte[(long)width * height * 3];
        Resample.LanczosPil8(image.Rgb, image.Width, image.Height, 3, resized, width, height);
        return new ImageData { Rgb = resized, Width = width, Height = height };
    }

    /// <summary>Places <paramref name="image"/> at (<paramref name="left"/>, <paramref name="top"/>) on a larger canvas and fills
    /// the rest with its mirror image, as <c>numpy.pad</c> does: <c>symmetric</c> when <paramref name="repeatEdge"/> is set, else
    /// <c>reflect</c>, which skips the edge pixel. Padding wider than the image keeps mirroring.</summary>
    public static ImageData PadRgb24Mirrored(ImageData image, int left, int top, int width, int height, bool repeatEdge)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (left < 0 || top < 0 || left + image.Width > width || top + image.Height > height)
            throw new ArgumentOutOfRangeException(nameof(width), $"A {image.Width}x{image.Height} image at ({left}, {top}) does not fit a {width}x{height} canvas.");
        int[] columns = MirrorIndices(image.Width, left, width, repeatEdge);
        int[] rows = MirrorIndices(image.Height, top, height, repeatEdge);
        byte[] padded = new byte[(long)width * height * 3];
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> source = image.Rgb.AsSpan(rows[y] * image.Width * 3, image.Width * 3);
            Span<byte> target = padded.AsSpan(y * width * 3, width * 3);
            for (int x = 0; x < width; x++)
                source.Slice(columns[x] * 3, 3).CopyTo(target[(x * 3)..]);
        }
        return new ImageData { Rgb = padded, Width = width, Height = height };
    }

    /// <summary>For each of <paramref name="total"/> positions, the source index of an axis of <paramref name="length"/> mirrored
    /// around its place at <paramref name="offset"/>.</summary>
    private static int[] MirrorIndices(int length, int offset, int total, bool repeatEdge)
    {
        int period = Math.Max(1, repeatEdge ? 2 * length : 2 * (length - 1));
        int[] indices = new int[total];
        for (int i = 0; i < total; i++)
        {
            int position = (((i - offset) % period) + period) % period;
            indices[i] = position < length ? position : (repeatEdge ? period - 1 : period) - position;
        }
        return indices;
    }

    /// <summary>The size PIL's <c>Image.thumbnail((limit, limit))</c> gives an image: unchanged when it already fits, else scaled to the limit with the
    /// other side rounded to the nearer of floor and ceil by aspect error (never below 1).</summary>
    public static (int Width, int Height) PilThumbnailSize(int width, int height, int limit)
    {
        if (width <= limit && height <= limit)
            return (width, height);
        double aspect = width / (double)height;
        int x = limit, y = limit;
        if (x / (double)y >= aspect)
            x = RoundAspect(y * aspect, n => Math.Abs(aspect - n / (double)y));
        else
            y = RoundAspect(x / aspect, n => n == 0 ? 0 : Math.Abs(aspect - x / (double)n));
        return (x, y);

        static int RoundAspect(double number, Func<int, double> key)
        {
            int floor = (int)Math.Floor(number), ceil = (int)Math.Ceiling(number);
            return Math.Max(key(ceil) < key(floor) ? ceil : floor, 1);
        }
    }

    /// <summary>Resizes RGB24 with PIL's BICUBIC (<see cref="Resample.BicubicPil8"/>); a same-size image is copied.</summary>
    public static byte[] ResizeRgb24BicubicPil(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Target size must be positive; got {width}x{height}.");
        byte[] dst = new byte[(long)width * height * 3];
        if (image.Width == width && image.Height == height)
            Array.Copy(image.Rgb, dst, dst.Length);
        else
            Resample.BicubicPil8(image.Rgb, image.Width, image.Height, 3, dst, width, height);
        return dst;
    }

    /// <summary>Covers <paramref name="width"/>×<paramref name="height"/> at the image's own aspect (a bicubic scale, then the
    /// smaller overhang centred and cropped away); the same size as the image returns it unchanged.</summary>
    public static ImageData CoverCrop(ImageData image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Crop size must be positive; got {width}x{height}.");
        if (image.Width == width && image.Height == height)
            return image;
        double scale = Math.Max(width / (double)image.Width, height / (double)image.Height);
        int scaledW = Math.Max(width, (int)Math.Ceiling(image.Width * scale));
        int scaledH = Math.Max(height, (int)Math.Ceiling(image.Height * scale));
        byte[] scaled = ResizeRgb24(image, scaledW, scaledH);
        int left = (scaledW - width) / 2, top = (scaledH - height) / 2;
        byte[] cropped = new byte[(long)width * height * 3];
        for (int row = 0; row < height; row++)
            Buffer.BlockCopy(scaled, ((top + row) * scaledW + left) * 3, cropped, row * width * 3, width * 3);
        return new ImageData { Rgb = cropped, Width = width, Height = height };
    }

    /// <summary>Aspect-preserving rescale to <paramref name="targetArea"/> pixels, each side snapped to a multiple of
    /// <paramref name="multiple"/> (ComfyUI's <c>sqrt(total / (w·h))</c> scale, same banker's rounding).</summary>
    public static (int Width, int Height) ScaleToArea(int width, int height, int targetArea, int multiple)
    {
        double scale = Math.Sqrt(targetArea / ((double)width * height));
        int scaledW = Math.Max(multiple, (int)Math.Round(width * scale / multiple) * multiple);
        int scaledH = Math.Max(multiple, (int)Math.Round(height * scale / multiple) * multiple);
        return (scaledW, scaledH);
    }

    /// <summary>Bicubic-resizes an image and collapses it to a single-channel L8 buffer via ITU-R BT.709 luminance — the right semantic when a mask arrives as a colored paint layer.</summary>
    public static byte[] ResizeGrayscale(ImageData image, int width, int height)
    {
        byte[] rgb = ResizeRgb24(image, width, height);
        byte[] gray = new byte[(long)width * height];
        for (int i = 0; i < gray.Length; i++)
        {
            float lum = 0.2126f * rgb[i * 3] + 0.7152f * rgb[i * 3 + 1] + 0.0722f * rgb[i * 3 + 2];
            gray[i] = (byte)Math.Clamp(MathF.Round(lum), 0f, 255f);
        }
        return gray;
    }

    /// <summary>Tightest box containing every mask pixel at or above <paramref name="threshold"/>, expanded by <paramref name="grow"/> pixels and clamped to the image. Returns null when the mask is entirely below the threshold — there is nothing to inpaint, and the caller must fall back to the full canvas.</summary>
    public static (int X, int Y, int Width, int Height)? MaskBounds(byte[] mask, int width, int height, int grow, byte threshold)
    {
        ArgumentNullException.ThrowIfNull(mask);
        int minX = width, minY = height, maxX = -1, maxY = -1;
        for (int y = 0; y < height; y++)
        {
            int row = y * width;
            for (int x = 0; x < width; x++)
            {
                if (mask[row + x] < threshold)
                {
                    continue;
                }
                if (x < minX) { minX = x; }
                if (x > maxX) { maxX = x; }
                if (y < minY) { minY = y; }
                if (y > maxY) { maxY = y; }
            }
        }
        if (maxX < 0)
        {
            return null;
        }
        minX = Math.Max(0, minX - grow);
        minY = Math.Max(0, minY - grow);
        maxX = Math.Min(width - 1, maxX + grow);
        maxY = Math.Min(height - 1, maxY + grow);
        return (minX, minY, maxX - minX + 1, maxY - minY + 1);
    }

    /// <summary>Copies an axis-aligned RGB24 sub-rectangle out of <paramref name="image"/>.</summary>
    public static ImageData CropRgb24(ImageData image, int x, int y, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        ValidateCrop(image.Width, image.Height, x, y, width, height);
        byte[] dst = new byte[(long)width * height * 3];
        for (int row = 0; row < height; row++)
        {
            Array.Copy(image.Rgb, ((long)(y + row) * image.Width + x) * 3, dst, (long)row * width * 3, (long)width * 3);
        }
        return new ImageData { Rgb = dst, Width = width, Height = height };
    }

    /// <summary>Copies an axis-aligned sub-rectangle out of a single-channel L8 buffer.</summary>
    public static byte[] CropGray(byte[] gray, int sourceWidth, int sourceHeight, int x, int y, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(gray);
        ValidateCrop(sourceWidth, sourceHeight, x, y, width, height);
        byte[] dst = new byte[(long)width * height];
        for (int row = 0; row < height; row++)
        {
            Array.Copy(gray, (long)(y + row) * sourceWidth + x, dst, (long)row * width, width);
        }
        return dst;
    }

    /// <summary>Alpha-composites <paramref name="patch"/> over <paramref name="canvas"/> at <paramref name="x"/>, <paramref name="y"/>, weighted per pixel by <paramref name="mask"/> (255 = take the patch, 0 = keep the canvas). Returns a new image; neither input is mutated.</summary>
    public static ImageData CompositeRgb24(ImageData canvas, ImageData patch, byte[] mask, int x, int y)
    {
        ArgumentNullException.ThrowIfNull(canvas);
        ArgumentNullException.ThrowIfNull(patch);
        ArgumentNullException.ThrowIfNull(mask);
        ValidateCrop(canvas.Width, canvas.Height, x, y, patch.Width, patch.Height);
        if (mask.LongLength < (long)patch.Width * patch.Height)
        {
            throw new ArgumentException($"Mask has {mask.LongLength} entries, expected {(long)patch.Width * patch.Height} for {patch.Width}x{patch.Height}.", nameof(mask));
        }
        byte[] dst = new byte[canvas.Rgb.LongLength];
        Array.Copy(canvas.Rgb, dst, canvas.Rgb.LongLength);
        for (int row = 0; row < patch.Height; row++)
        {
            long canvasBase = ((long)(y + row) * canvas.Width + x) * 3;
            long patchBase = (long)row * patch.Width * 3;
            long maskBase = (long)row * patch.Width;
            for (int col = 0; col < patch.Width; col++)
            {
                float weight = mask[maskBase + col] / 255f;
                if (weight <= 0f)
                {
                    continue;
                }
                for (int channel = 0; channel < 3; channel++)
                {
                    long dstIdx = canvasBase + col * 3 + channel;
                    float blended = patch.Rgb[patchBase + col * 3 + channel] * weight + dst[dstIdx] * (1f - weight);
                    dst[dstIdx] = (byte)Math.Clamp(MathF.Round(blended), 0f, 255f);
                }
            }
        }
        return new ImageData { Rgb = dst, Width = canvas.Width, Height = canvas.Height };
    }

    /// <summary>Zeroes every mask pixel below <paramref name="threshold"/>, so a blurred edge does not bleed the patch into pixels the user never selected.</summary>
    public static void ThresholdInPlace(byte[] mask, byte threshold)
    {
        ArgumentNullException.ThrowIfNull(mask);
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] < threshold)
            {
                mask[i] = 0;
            }
        }
    }

    /// <summary>Prepares a mask for the final paste: hard-edged like SwarmUI's ThresholdMask, or soft (only zero bytes
    /// dropped) when <paramref name="unthresholded"/>. Any nonzero byte counts: 1/255 is above SwarmUI's 0.001.</summary>
    public static void ApplyCompositePolicy(byte[] mask, bool unthresholded)
    {
        if (unthresholded)
        {
            ThresholdInPlace(mask, 1);
        }
        else
        {
            BinarizeInPlace(mask, 1);
        }
    }

    /// <summary>Hard threshold like SwarmUI's ThresholdMask: values at or above <paramref name="threshold"/> become 255, the rest 0.</summary>
    public static void BinarizeInPlace(byte[] mask, byte threshold)
    {
        ArgumentNullException.ThrowIfNull(mask);
        for (int i = 0; i < mask.Length; i++)
        {
            mask[i] = mask[i] >= threshold ? (byte)255 : (byte)0;
        }
    }

    private static void ValidateCrop(int sourceWidth, int sourceHeight, int x, int y, int width, int height)
    {
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), $"Crop size must be positive; got {width}x{height}.");
        }
        if (x < 0 || y < 0 || x + width > sourceWidth || y + height > sourceHeight)
        {
            throw new ArgumentOutOfRangeException(nameof(x), $"Crop {width}x{height} at ({x},{y}) falls outside {sourceWidth}x{sourceHeight}.");
        }
    }

    /// <summary>Per-side dilation radius for a Mask Grow value; SwarmMaskGrow runs (grow + 1) / 2 single-pixel passes.</summary>
    public static int GrowRadius(int grow) => grow > 0 ? (grow + 1) / 2 : 0;

    /// <summary>Separable max-filter dilation over a Chebyshev window of <paramref name="radius"/>: two 1-D passes, O(W·H·R) instead of O(W·H·R²). Approximates a square morphological dilation — close enough for mask edges.</summary>
    public static void DilateInPlace(byte[] mask, int width, int height, int radius)
    {
        ArgumentNullException.ThrowIfNull(mask);
        if (radius <= 0)
        {
            return;
        }
        byte[] tmp = new byte[mask.Length];
        for (int y = 0; y < height; y++)
        {
            int rowOff = y * width;
            for (int x = 0; x < width; x++)
            {
                int x0 = Math.Max(0, x - radius);
                int x1 = Math.Min(width - 1, x + radius);
                byte mx = 0;
                for (int xi = x0; xi <= x1; xi++)
                {
                    byte v = mask[rowOff + xi];
                    if (v > mx)
                    {
                        mx = v;
                    }
                }
                tmp[rowOff + x] = mx;
            }
        }
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                int y0 = Math.Max(0, y - radius);
                int y1 = Math.Min(height - 1, y + radius);
                byte mx = 0;
                for (int yi = y0; yi <= y1; yi++)
                {
                    byte v = tmp[yi * width + x];
                    if (v > mx)
                    {
                        mx = v;
                    }
                }
                mask[y * width + x] = mx;
            }
        }
    }

    /// <summary>Separable Gaussian blur of a single-channel buffer with edge-clamped taps, kernel radius <c>ceil(3σ)</c>.</summary>
    public static void GaussianBlurInPlace(byte[] mask, int width, int height, float sigma)
    {
        ArgumentNullException.ThrowIfNull(mask);
        if (sigma < 1e-3f)
        {
            return;
        }
        int radius = Math.Max(1, (int)MathF.Ceiling(sigma * 3f));
        float[] kernel = new float[radius * 2 + 1];
        float twoSigmaSq = 2f * sigma * sigma;
        float sum = 0f;
        for (int i = -radius; i <= radius; i++)
        {
            float w = MathF.Exp(-(i * i) / twoSigmaSq);
            kernel[i + radius] = w;
            sum += w;
        }
        for (int i = 0; i < kernel.Length; i++)
        {
            kernel[i] /= sum;
        }
        float[] tmp = new float[mask.Length];
        for (int y = 0; y < height; y++)
        {
            int rowOff = y * width;
            for (int x = 0; x < width; x++)
            {
                float acc = 0f;
                for (int k = -radius; k <= radius; k++)
                {
                    acc += kernel[k + radius] * mask[rowOff + Math.Clamp(x + k, 0, width - 1)];
                }
                tmp[rowOff + x] = acc;
            }
        }
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                float acc = 0f;
                for (int k = -radius; k <= radius; k++)
                {
                    acc += kernel[k + radius] * tmp[Math.Clamp(y + k, 0, height - 1) * width + x];
                }
                mask[y * width + x] = (byte)Math.Clamp(MathF.Round(acc), 0f, 255f);
            }
        }
    }

    /// <summary>Packs an interleaved RGB24 buffer into a <c>[1, 3, H, W]</c> F32 tensor in <c>[0, 1]</c>.</summary>
    public static unsafe Tensor RgbToTensorZeroOne(ReadOnlySpan<byte> rgb, int width, int height)
    {
        Tensor output = new Tensor(new TensorShape(1, 3, height, width), DType.F32);
        float* dp = (float*)output.DataPointer;
        int spatial = width * height;
        for (int c = 0; c < 3; c++)
        {
            long chOff = (long)c * spatial;
            for (int i = 0; i < spatial; i++)
            {
                dp[chOff + i] = rgb[i * 3 + c] / 255f;
            }
        }
        return output;
    }

    /// <summary>Packs an interleaved RGB24 buffer into a <c>[1, 3, H, W]</c> F32 tensor in <c>[-1, 1]</c>.</summary>
    public static unsafe Tensor RgbToTensorMinusOneOne(ReadOnlySpan<byte> rgb, int width, int height)
    {
        Tensor output = new Tensor(new TensorShape(1, 3, height, width), DType.F32);
        float* dp = (float*)output.DataPointer;
        int spatial = width * height;
        const float Inv127_5 = 1f / 127.5f;
        for (int c = 0; c < 3; c++)
        {
            long chOff = (long)c * spatial;
            for (int i = 0; i < spatial; i++)
            {
                dp[chOff + i] = rgb[i * 3 + c] * Inv127_5 - 1f;
            }
        }
        return output;
    }

    /// <summary>Packs a single-channel L8 buffer into a <c>[1, 1, H, W]</c> F32 tensor normalized to <c>[0, 1]</c>.</summary>
    public static unsafe Tensor GrayToMaskTensor(byte[] gray, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(gray);
        Tensor tensor = new Tensor(new TensorShape(1, 1, height, width), DType.F32);
        float* dp = (float*)tensor.DataPointer;
        const float Inv255 = 1f / 255f;
        for (int i = 0; i < gray.Length; i++)
        {
            dp[i] = gray[i] * Inv255;
        }
        return tensor;
    }

    /// <summary>Joins two images side by side at the left image's height. The right one is resized to that height, keeping its aspect,
    /// and the rows meet with no gap, as core Image Stitch joins them. When the joined image would exceed <paramref name="maxArea"/>
    /// pixels, both are shrunk by one factor first, so a very wide right-hand image cannot allocate an unbounded join.</summary>
    public static ImageData StitchHorizontal(ImageData left, ImageData right, long maxArea)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxArea);
        double joinedArea = ((double)left.Width + (double)right.Width * left.Height / right.Height) * left.Height;
        if (joinedArea <= maxArea)
            return JoinRows(left, right);
        double scale = Math.Sqrt(maxArea / joinedArea);
        int shrunkWidth = Math.Max(1, (int)Math.Round(left.Width * scale, MidpointRounding.ToEven));
        int shrunkHeight = Math.Max(1, (int)Math.Round(left.Height * scale, MidpointRounding.ToEven));
        ImageData shrunkLeft = new() { Rgb = ResizeRgb24(left, shrunkWidth, shrunkHeight), Width = shrunkWidth, Height = shrunkHeight };
        return JoinRows(shrunkLeft, right);
    }

    /// <summary>Joins the rows of <paramref name="left"/> and <paramref name="right"/>, resizing the right one to the left's height.</summary>
    private static ImageData JoinRows(ImageData left, ImageData right)
    {
        int height = left.Height;
        int rightWidth = Math.Max(1, (int)Math.Round((double)right.Width * height / right.Height, MidpointRounding.ToEven));
        byte[] rightRgb = right.Width == rightWidth && right.Height == height ? right.Rgb : ResizeRgb24(right, rightWidth, height);
        int width = left.Width + rightWidth;
        byte[] rgb = new byte[checked((long)width * height * 3)];
        int leftRow = left.Width * 3, rightRow = rightWidth * 3;
        for (int y = 0; y < height; y++)
        {
            Buffer.BlockCopy(left.Rgb, y * leftRow, rgb, y * width * 3, leftRow);
            Buffer.BlockCopy(rightRgb, y * rightRow, rgb, (y * width + left.Width) * 3, rightRow);
        }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }
}
