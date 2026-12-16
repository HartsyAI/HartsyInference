using HartsyInference.Engine.Requests;
using HartsyInference.Vision.Codec;

namespace HartsyInference.Engine.Features;

/// <summary>Decodes an encoded image (PNG today) into the raw RGB24 <see cref="ImageData"/> the request contract carries. Every transport needs this: the contract is deliberately raster-only so the Engine has no host image dependency, but a CLI has a file path and an HTTP client has base64 — neither has loose RGB bytes.</summary>
public static class ImageDataCodec
{
    /// <summary>Decodes PNG or baseline JPEG bytes (the format is read from the leading bytes). Throws with the detected signature named when the format is not one we decode, because "invalid image" on a JPEG upload is a slow thing to diagnose from the client side.</summary>
    public static ImageData Decode(ReadOnlySpan<byte> encoded)
    {
        if (JpegDecoder.IsJpeg(encoded))
        {
            (byte[] jpg, int jw, int jh) = JpegDecoder.Decode(encoded);
            return new ImageData { Rgb = jpg, Width = jw, Height = jh };
        }
        RequirePng(encoded);
        (byte[] rgb, int width, int height) = PngDecoder.Decode(encoded);
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    /// <summary>Decodes PNG or baseline JPEG bytes upright, as PIL's <c>ImageOps.exif_transpose(image).convert("RGB")</c> reads them: the EXIF
    /// orientation (a JPEG APP1 block or a PNG <c>eXIf</c> chunk) is applied and any alpha is dropped.</summary>
    public static ImageData DecodeUpright(ReadOnlySpan<byte> encoded)
    {
        if (JpegDecoder.IsJpeg(encoded))
        {
            return Decode(encoded);
        }
        RequirePng(encoded);
        DecodedPng png = PngDecoder.DecodeWithAlpha(encoded);
        return new ImageData { Rgb = png.Rgb, Width = png.Width, Height = png.Height };
    }

    /// <summary>Decodes PNG or baseline JPEG bytes upright and keeps a PNG's alpha as <see cref="ImageData.Alpha"/>: the EXIF orientation is applied
    /// to the pixels and the alpha plane together, and an opaque PNG or a JPEG yields a null alpha plane. The one decode a request image takes when its
    /// consumer flattens transparency itself (a vision-language model's own loader composites onto white after rotating).</summary>
    public static ImageData DecodeUprightWithAlpha(ReadOnlySpan<byte> encoded)
    {
        if (JpegDecoder.IsJpeg(encoded))
        {
            return Decode(encoded);
        }
        RequirePng(encoded);
        DecodedPng png = PngDecoder.DecodeWithAlpha(encoded);
        return new ImageData { Rgb = png.Rgb, Alpha = png.Alpha, Width = png.Width, Height = png.Height };
    }

    /// <summary>The base64 form of <see cref="DecodeUprightWithAlpha"/>, tolerating a <c>data:image/png;base64,</c> prefix.</summary>
    public static ImageData DecodeBase64UprightWithAlpha(string base64) => DecodeUprightWithAlpha(Base64Payload(base64));

    /// <summary>Decodes a base64 payload, tolerating a <c>data:image/png;base64,</c> prefix since browser clients send data URIs verbatim.</summary>
    public static ImageData DecodeBase64(string base64) => Decode(Base64Payload(base64));

    /// <summary>Decodes a base64 PNG and keeps its alpha as <see cref="ImageData.Alpha"/>, so a matte-aware consumer (HairDeck) can use the mask.
    /// An opaque PNG yields a null alpha plane.</summary>
    public static ImageData DecodeBase64WithAlpha(string base64)
    {
        byte[] bytes = Base64Payload(base64);
        if (JpegDecoder.IsJpeg(bytes)) return Decode(bytes);   // JPEG has no alpha plane
        RequirePng(bytes);
        DecodedPng png = PngDecoder.DecodeWithAlpha(bytes);
        return new ImageData { Rgb = png.Rgb, Alpha = png.Alpha, Width = png.Width, Height = png.Height };
    }

    private static byte[] Base64Payload(string base64)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(base64);
        string payload = base64.Trim();
        int comma = payload.IndexOf(',');
        if (payload.StartsWith("data:", StringComparison.OrdinalIgnoreCase) && comma > 0)
        {
            payload = payload[(comma + 1)..];
        }
        try
        {
            return Convert.FromBase64String(payload);
        }
        catch (FormatException ex)
        {
            throw new ArgumentException("Image is not valid base64.", nameof(base64), ex);
        }
    }

    private static void RequirePng(ReadOnlySpan<byte> encoded)
    {
        if (encoded.Length < 8)
        {
            throw new ArgumentException($"Image data is too short to identify ({encoded.Length} bytes).", nameof(encoded));
        }
        if (!IsPng(encoded))
        {
            throw new NotSupportedException(
                $"Unsupported image format (leading bytes {Describe(encoded)}). The engine decodes PNG and baseline JPEG; re-encode the image as one of them.");
        }
    }

    private static bool IsPng(ReadOnlySpan<byte> data) =>
        data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47;

    private static string Describe(ReadOnlySpan<byte> data)
    {
        if (data.Length >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
        {
            return "JPEG";
        }
        if (data.Length >= 2 && data[0] == 0x42 && data[1] == 0x4D)
        {
            return "BMP";
        }
        if (data.Length >= 4 && data[0] == 0x52 && data[1] == 0x49 && data[2] == 0x46 && data[3] == 0x46)
        {
            return "RIFF/WebP";
        }
        return $"0x{data[0]:X2}{data[1]:X2}";
    }
}
