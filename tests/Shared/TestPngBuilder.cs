using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace HartsyInference.Tests.Shared;

/// <summary>Builds small PNG files by hand, with the chunks a test needs (a palette, a transparency table, an EXIF orientation). Rows are given already packed at
/// the bit depth, with filter 0; the CRCs are zero because the decoder does not check them.</summary>
public static class TestPngBuilder
{
    /// <summary>A PNG of <paramref name="colorType"/> (0 grey, 2 RGB, 3 palette, 4 grey+alpha, 6 RGBA) whose <paramref name="rows"/> are packed scanlines.
    /// <paramref name="extraChunks"/> go before the image data.</summary>
    public static byte[] Build(int width, int height, int bitDepth, int colorType, byte[][] rows, params byte[][] extraChunks)
    {
        List<byte> filtered = [];
        foreach (byte[] row in rows)
        {
            filtered.Add(0);
            filtered.AddRange(row);
        }

        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4), height);
        ihdr[8] = (byte)bitDepth;
        ihdr[9] = (byte)colorType;

        using MemoryStream compressed = new();
        using (ZLibStream zlib = new(compressed, CompressionLevel.Optimal, leaveOpen: true))
        {
            zlib.Write(filtered.ToArray());
        }

        List<byte> png = [137, 80, 78, 71, 13, 10, 26, 10];
        png.AddRange(Chunk("IHDR", ihdr));
        foreach (byte[] chunk in extraChunks)
        {
            png.AddRange(chunk);
        }

        png.AddRange(Chunk("IDAT", compressed.ToArray()));
        png.AddRange(Chunk("IEND", []));
        return [.. png];
    }

    /// <summary>One chunk: length, type, body and a zero CRC.</summary>
    public static byte[] Chunk(string type, byte[] body)
    {
        byte[] chunk = new byte[12 + body.Length];
        BinaryPrimitives.WriteInt32BigEndian(chunk.AsSpan(0), body.Length);
        Encoding.ASCII.GetBytes(type).CopyTo(chunk, 4);
        body.CopyTo(chunk, 8);
        return chunk;
    }

    /// <summary>An <c>eXIf</c> chunk whose only entry is the orientation tag.</summary>
    public static byte[] ExifOrientation(int orientation)
    {
        byte[] tiff = new byte[8 + 2 + 12 + 4];
        tiff[0] = (byte)'I';
        tiff[1] = (byte)'I';
        BinaryPrimitives.WriteUInt16LittleEndian(tiff.AsSpan(2), 42);
        BinaryPrimitives.WriteUInt32LittleEndian(tiff.AsSpan(4), 8);
        BinaryPrimitives.WriteUInt16LittleEndian(tiff.AsSpan(8), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(tiff.AsSpan(10), 0x0112);
        BinaryPrimitives.WriteUInt16LittleEndian(tiff.AsSpan(12), 3);
        BinaryPrimitives.WriteUInt32LittleEndian(tiff.AsSpan(14), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(tiff.AsSpan(18), (ushort)orientation);
        return Chunk("eXIf", tiff);
    }

    /// <summary>A 2 x 1 RGBA PNG: an opaque red pixel and a half-transparent green one, turned a quarter clockwise by an orientation 6 chunk, so a decoder
    /// that applies it returns 1 x 2 with the red pixel on top and alpha [255, 128].</summary>
    public static byte[] RotatedTransparentPage() =>
        Build(2, 1, 8, 6, [[255, 0, 0, 255, 0, 255, 0, 128]], ExifOrientation(6));
}
