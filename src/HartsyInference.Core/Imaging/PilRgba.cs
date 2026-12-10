namespace HartsyInference.Core.Imaging;

/// <summary>Pillow's 8-bit RGBA filtering: an RGBA image is filtered premultiplied (<c>RGBa</c>), so a transparent pixel does not bleed
/// its colour into its neighbours. Written in Pillow's integer arithmetic so the result matches Pillow's pixels.</summary>
public static class PilRgba
{
    /// <summary>Multiplies each colour by its alpha, in place: <c>c·a / 255</c> rounded as Pillow's <c>MULDIV255</c>.</summary>
    public static void Premultiply(byte[] rgba)
    {
        for (int i = 0; i < rgba.Length; i += 4)
        {
            for (int c = 0; c < 3; c++)
            {
                int t = rgba[i + c] * rgba[i + 3] + 128;
                rgba[i + c] = (byte)((t + (t >> 8)) >> 8);
            }
        }
    }

    /// <summary>Divides each colour by its alpha, in place: <c>255·c / a</c> truncated and clipped; a transparent pixel becomes black.</summary>
    public static void Unpremultiply(byte[] rgba)
    {
        for (int i = 0; i < rgba.Length; i += 4)
        {
            int a = rgba[i + 3];
            for (int c = 0; c < 3; c++)
                rgba[i + c] = a == 0 ? (byte)0 : (byte)Math.Min(255 * rgba[i + c] / a, 255);
        }
    }

    /// <summary><c>Image.resize(size, LANCZOS)</c> of an interleaved RGBA image, in one call: premultiply, filter all four channels,
    /// divide back. The input is not changed.</summary>
    public static byte[] ResizeLanczos(byte[] rgba, int width, int height, int outWidth, int outHeight)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        if (rgba.Length != (long)width * height * 4)
            throw new ArgumentException($"An RGBA buffer of {width}x{height} needs {(long)width * height * 4} bytes; got {rgba.Length}.", nameof(rgba));
        byte[] premultiplied = (byte[])rgba.Clone();
        Premultiply(premultiplied);
        byte[] resized = new byte[(long)outWidth * outHeight * 4];
        Resample.LanczosPil8(premultiplied, width, height, 4, resized, outWidth, outHeight);
        Unpremultiply(resized);
        return resized;
    }
}
