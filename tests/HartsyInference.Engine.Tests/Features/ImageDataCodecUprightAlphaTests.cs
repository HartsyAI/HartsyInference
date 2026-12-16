using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A request image reaches a vision-language model upright and with its coverage plane, whichever transport it came by: the model's own loader
/// rotates it and composites it onto white, so an image that arrives rotated or without its alpha reads differently from the one the user sent.</summary>
public sealed class ImageDataCodecUprightAlphaTests
{
    [Fact]
    public void ARgbaPngKeepsItsAlphaAndIsRotatedByItsOrientation()
    {
        // 2 x 1: a red opaque pixel and a green half-transparent one. Orientation 6 turns it a quarter clockwise into 1 x 2: the left pixel ends on top.
        byte[] png = Png(width: 2, height: 1, bitDepth: 8, colorType: 6, rows: [[255, 0, 0, 255, 0, 255, 0, 128]], Chunk("eXIf", Tiff(6)));

        ImageData image = ImageDataCodec.DecodeUprightWithAlpha(png);

        Assert.Equal((1, 2), (image.Width, image.Height));
        Assert.Equal([255, 0, 0, 0, 255, 0], image.Rgb);
        Assert.Equal([255, 128], image.Alpha);
        Assert.True(image.HasAlpha);
    }

    [Fact]
    public void ABase64DataUriDecodesTheSameWay()
    {
        byte[] png = Png(2, 1, 8, 6, [[255, 0, 0, 255, 0, 255, 0, 128]], Chunk("eXIf", Tiff(6)));

        ImageData image = ImageDataCodec.DecodeBase64UprightWithAlpha("data:image/png;base64," + Convert.ToBase64String(png));

        Assert.Equal([255, 128], image.Alpha);
        Assert.Equal((1, 2), (image.Width, image.Height));
    }

    [Fact]
    public void APalettePngWithATransparentEntryDecodes()
    {
        byte[] png = Png(2, 1, 8, 3, [[0, 1]], Chunk("PLTE", [9, 9, 9, 200, 100, 50]), Chunk("tRNS", [0]));

        ImageData image = ImageDataCodec.DecodeUprightWithAlpha(png);

        Assert.Equal([9, 9, 9, 200, 100, 50], image.Rgb);
        Assert.Equal([0, 255], image.Alpha);
    }

    [Fact]
    public void AnOpaqueRgbPngHasNoAlphaPlane()
    {
        byte[] png = Png(1, 1, 8, 2, [[1, 2, 3]]);

        Assert.Null(ImageDataCodec.DecodeUprightWithAlpha(png).Alpha);
    }

    [Fact]
    public void ATransparentPageFlattensOntoWhiteLikeTheModelsOwnLoader()
    {
        // Half-transparent black over white is mid grey (127 or 128 by rounding); a fully transparent pixel is white whatever its colour.
        ImageData page = ImageDataCodec.DecodeUprightWithAlpha(Png(2, 1, 8, 6, [[0, 0, 0, 128, 10, 20, 30, 0]]));

        byte[] flat = DeepseekOcrRuntime.FlattenOnWhite(page);

        Assert.InRange(flat[0], 126, 128);
        Assert.Equal([255, 255, 255], flat[3..6]);
    }

    private static byte[] Png(int width, int height, int bitDepth, int colorType, byte[][] rows, params byte[][] extraChunks)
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

    private static byte[] Chunk(string type, byte[] body)
    {
        byte[] chunk = new byte[12 + body.Length];
        BinaryPrimitives.WriteInt32BigEndian(chunk.AsSpan(0), body.Length);
        Encoding.ASCII.GetBytes(type).CopyTo(chunk, 4);
        body.CopyTo(chunk, 8);
        return chunk;
    }

    /// <summary>A little-endian TIFF block whose only IFD entry is the orientation tag.</summary>
    private static byte[] Tiff(int orientation)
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
        return tiff;
    }
}
