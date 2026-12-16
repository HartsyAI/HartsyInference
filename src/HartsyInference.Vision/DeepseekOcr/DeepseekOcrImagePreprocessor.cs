using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.DeepseekOcr;

/// <summary>The DeepSeek-OCR image path for one view without tiling: the picture is fitted inside a square of <c>size</c> pixels keeping its aspect
/// (PIL <c>ImageOps.pad</c>: bicubic resize, centred, the rest filled with the mean colour), then normalised with mean and std 0.5.</summary>
/// <remarks>Transparency and EXIF orientation are the caller's: the model's own inference code flattens alpha onto white and applies the EXIF
/// rotation before padding. Sizes follow PIL's <c>ImageOps.contain</c> rounding (half to even) and its centring offset (rounded).</remarks>
public static class DeepseekOcrImagePreprocessor
{
    /// <summary>Fill value of the padding, <c>int(0.5 * 255)</c>.</summary>
    public const byte PadValue = 127;

    /// <summary>The padded <c>size</c> x <c>size</c> RGB24 picture, before normalisation.</summary>
    public static byte[] Pad(ReadOnlySpan<byte> rgb, int width, int height, int size)
    {
        if (width <= 0 || height <= 0 || size <= 0 || rgb.Length != (long)width * height * 3)
            throw new ArgumentException($"A {width}x{height} RGB24 image needs {(long)width * height * 3} bytes, got {rgb.Length}.", nameof(rgb));
        int newWidth = size, newHeight = size;
        // PIL compares the ratios as floats and only changes the side that has to shrink.
        double imageRatio = (double)width / height;
        if (imageRatio > 1d)
            newHeight = (int)Math.Round((double)height / width * size, MidpointRounding.ToEven);
        else if (imageRatio < 1d)
            newWidth = (int)Math.Round((double)width / height * size, MidpointRounding.ToEven);
        newWidth = Math.Max(1, newWidth);
        newHeight = Math.Max(1, newHeight);

        byte[] resized;
        if (newWidth == width && newHeight == height)
        {
            resized = rgb.ToArray();
        }
        else
        {
            resized = new byte[(long)newWidth * newHeight * 3];
            Resample.BicubicPil8(rgb, width, height, 3, resized, newWidth, newHeight);
        }
        if (newWidth == size && newHeight == size) return resized;

        byte[] output = new byte[(long)size * size * 3];
        Array.Fill(output, PadValue);
        int offsetX = newWidth != size ? (int)Math.Round((size - newWidth) * 0.5, MidpointRounding.ToEven) : 0;
        int offsetY = newHeight != size ? (int)Math.Round((size - newHeight) * 0.5, MidpointRounding.ToEven) : 0;
        for (int y = 0; y < newHeight; y++)
            Buffer.BlockCopy(resized, y * newWidth * 3, output, ((y + offsetY) * size + offsetX) * 3, newWidth * 3);
        return output;
    }

    /// <summary>Pads and normalises: an F32 <c>[1, 3, size, size]</c> tensor with <c>(v / 255 − 0.5) / 0.5</c> per channel (caller owns).</summary>
    public static unsafe Tensor Preprocess(ReadOnlySpan<byte> rgb, int width, int height, int size)
    {
        byte[] square = Pad(rgb, width, height, size);
        Tensor tensor = new(new TensorShape(1, 3, size, size), DType.F32);
        float* dst = (float*)tensor.DataPointer;
        long plane = (long)size * size;
        for (long i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
                dst[c * plane + i] = (square[i * 3 + c] / 255f - 0.5f) / 0.5f;
        }
        return tensor;
    }
}
