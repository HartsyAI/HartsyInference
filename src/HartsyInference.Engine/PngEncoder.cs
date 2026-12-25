using System.Buffers.Binary;
using System.IO.Compression;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine;

/// <summary>Encodes tightly-packed 24-bit RGB pixel data (plus an optional 8-bit alpha plane) into an in-memory PNG,
/// using the runtime's built-in zlib so no external image library is pulled in. PNG is preferred over BMP for saved
/// artifacts: it is universally viewable, lossless, and far smaller.</summary>
public static class PngEncoder
{
    private static readonly byte[] Signature = { 0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A };

    /// <summary>Encodes <paramref name="rgb"/> (row-major, top-to-bottom, 3 bytes/pixel R,G,B) as a color-type-2 PNG.</summary>
    public static byte[] Encode(byte[] rgb, int width, int height) => Encode(rgb, null, width, height);

    /// <summary>Encodes an engine image: color-type-6 (RGBA) when it carries a sized alpha plane, else color-type-2.</summary>
    public static byte[] Encode(ImageData image)
    {
        ArgumentNullException.ThrowIfNull(image);
        return Encode(image.Rgb, image.HasAlpha ? image.Alpha : null, image.Width, image.Height);
    }

    /// <summary>Encodes <paramref name="rgb"/> with a straight <paramref name="alpha"/> plane (1 byte/pixel, 255 =
    /// opaque) as a color-type-6 PNG; a null <paramref name="alpha"/> produces the plain truecolor form.</summary>
    public static byte[] Encode(byte[] rgb, byte[]? alpha, int width, int height)
    {
        if (width <= 0 || height <= 0)
            throw new ArgumentException($"Invalid image dimensions {width}x{height}.");
        if (rgb.Length < (long)width * height * 3)
            throw new ArgumentException($"RGB buffer too small: {rgb.Length} < {(long)width * height * 3}.");
        if (alpha is not null && alpha.Length < (long)width * height)
            throw new ArgumentException($"Alpha buffer too small: {alpha.Length} < {(long)width * height}.");

        return EncodeScanlines(FilterScanlines(rgb, alpha, width, height), width, height, 8, alpha is null ? (byte)2 : (byte)6);
    }

    /// <summary>Writes a single-channel plane at its original precision. Sixteen-bit samples are in network byte order.</summary>
    public static byte[] EncodeGray(ReadOnlySpan<byte> samples, int width, int height, int bitDepth)
    {
        if (bitDepth is not (8 or 16)) throw new ArgumentOutOfRangeException(nameof(bitDepth));
        if (width <= 0 || height <= 0 || (long)width * height * (bitDepth / 8) != samples.Length)
            throw new ArgumentException("Expected exactly one sample per pixel.", nameof(samples));
        int stride = checked(width * (bitDepth / 8));
        byte[] raw = new byte[checked((stride + 1) * height)];
        for (int y = 0; y < height; y++)
            samples.Slice(y * stride, stride).CopyTo(raw.AsSpan(y * (stride + 1) + 1));
        return EncodeScanlines(raw, width, height, (byte)bitDepth, 0);
    }

    private static byte[] EncodeScanlines(byte[] rows, int width, int height, byte depth, byte colorType)
    {
        using MemoryStream png = new MemoryStream();
        png.Write(Signature, 0, Signature.Length);

        Span<byte> ihdr = stackalloc byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr[..4], width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.Slice(4, 4), height);
        ihdr[8] = depth;
        ihdr[9] = colorType;
        ihdr[10] = 0; // deflate
        ihdr[11] = 0; // adaptive filtering
        ihdr[12] = 0; // no interlace
        WriteChunk(png, "IHDR", ihdr);

        WriteChunk(png, "IDAT", Deflate(rows));
        WriteChunk(png, "IEND", ReadOnlySpan<byte>.Empty);
        return png.ToArray();
    }

    // Prepend the per-scanline filter byte (0 = None) that PNG requires ahead of each row's raw pixels, interleaving
    // the alpha plane into the fourth byte of every pixel when one is present.
    private static byte[] FilterScanlines(byte[] rgb, byte[]? alpha, int width, int height)
    {
        int bytesPerPixel = alpha is null ? 3 : 4;
        int stride = width * bytesPerPixel;
        byte[] raw = new byte[(stride + 1) * height];
        for (int y = 0; y < height; y++)
        {
            int dst = y * (stride + 1);
            raw[dst] = 0;
            if (alpha is null)
            {
                Array.Copy(rgb, y * stride, raw, dst + 1, stride);
                continue;
            }
            int srcPixel = y * width;
            for (int x = 0; x < width; x++)
            {
                int src = (srcPixel + x) * 3;
                int o = dst + 1 + x * 4;
                raw[o] = rgb[src];
                raw[o + 1] = rgb[src + 1];
                raw[o + 2] = rgb[src + 2];
                raw[o + 3] = alpha[srcPixel + x];
            }
        }
        return raw;
    }

    private static byte[] Deflate(byte[] data)
    {
        using MemoryStream compressed = new MemoryStream();
        using (ZLibStream zlib = new ZLibStream(compressed, CompressionLevel.Optimal, leaveOpen: true))
            zlib.Write(data, 0, data.Length);
        return compressed.ToArray();
    }

    private static void WriteChunk(Stream png, string type, ReadOnlySpan<byte> payload)
    {
        Span<byte> length = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(length, payload.Length);
        png.Write(length);

        byte[] typeAndData = new byte[4 + payload.Length];
        typeAndData[0] = (byte)type[0];
        typeAndData[1] = (byte)type[1];
        typeAndData[2] = (byte)type[2];
        typeAndData[3] = (byte)type[3];
        payload.CopyTo(typeAndData.AsSpan(4));
        png.Write(typeAndData, 0, typeAndData.Length);

        Span<byte> crc = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crc, Crc32(typeAndData));
        png.Write(crc);
    }

    private static readonly uint[] CrcTable = BuildCrcTable();

    private static uint[] BuildCrcTable()
    {
        uint[] table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++)
                c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[n] = c;
        }
        return table;
    }

    /// <summary>IEEE CRC-32 used by PNG chunks; shared with bounded evidence validation.</summary>
    public static uint Crc32(ReadOnlySpan<byte> data)
    {
        uint c = 0xFFFFFFFFu;
        foreach (byte b in data)
            c = CrcTable[(c ^ b) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }
}
