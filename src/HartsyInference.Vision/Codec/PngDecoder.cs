using System.Buffers.Binary;
using System.IO.Compression;

namespace HartsyInference.Vision.Codec;

/// <summary>Minimal pure-C# PNG decoder for RGB (color type 2), RGBA (color type 6), greyscale (color type 0) and
/// greyscale with alpha (color type 4) at 8 bits per channel, and palette images (color type 3) at 1, 2, 4 or 8 bits, non-interlaced;
/// a grey sample is written to all three channels, and a palette's <c>tRNS</c> entries become the alpha plane.
/// Returns HWC-packed RGB u8, the same input format every <c>HartsyInference.Vision</c> pipeline expects.
/// Deliberately unsupported: 16-bit channels, sub-byte grey depths, and Adam7 interlacing (obsolete);
/// unsupported formats throw <see cref="NotSupportedException"/> with a descriptive message so callers can
/// fall back to an external decoder or pre-convert images.</summary>
public static class PngDecoder
{
    private static readonly byte[] _pngSignature = [137, 80, 78, 71, 13, 10, 26, 10];

    /// <summary>Decodes a PNG file from disk.</summary>
    public static (byte[] rgb, int width, int height) DecodeFromFile(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        byte[] bytes = File.ReadAllBytes(path);
        return Decode(bytes);
    }

    /// <summary>Decodes a PNG from raw bytes. Returns HWC-packed RGB u8, the source width, and height; alpha and EXIF orientation are dropped.</summary>
    public static (byte[] rgb, int width, int height) Decode(ReadOnlySpan<byte> data)
    {
        DecodedPng png = Parse(data, applyOrientation: false);
        return (png.Rgb, png.Width, png.Height);
    }

    /// <summary>Decodes a PNG with its alpha (RGBA, or RGB with a colour-key <c>tRNS</c> chunk) and applies its <c>eXIf</c>
    /// orientation to the pixels the way PIL's <c>ImageOps.exif_transpose</c> does.</summary>
    public static DecodedPng DecodeWithAlpha(ReadOnlySpan<byte> data) => Parse(data, applyOrientation: true);

    private static DecodedPng Parse(ReadOnlySpan<byte> data, bool applyOrientation)
    {
        if (data.Length < 8 || !data.Slice(0, 8).SequenceEqual(_pngSignature))
            throw new ArgumentException("Not a PNG file — signature mismatch.", nameof(data));

        int offset = 8;
        int width = 0, height = 0, bitDepth = 0, colorType = -1, interlace = 0;
        List<byte[]> idatChunks = new();
        byte[]? transparency = null;
        byte[]? palette = null;
        byte[]? exif = null;

        while (offset < data.Length)
        {
            if (offset + 8 > data.Length)
                throw new InvalidDataException("PNG chunk header truncated.");
            int chunkLength = BinaryPrimitives.ReadInt32BigEndian(data.Slice(offset));
            string chunkType = System.Text.Encoding.ASCII.GetString(data.Slice(offset + 4, 4));
            offset += 8;
            if (offset + chunkLength + 4 > data.Length)
                throw new InvalidDataException($"PNG chunk '{chunkType}' truncated.");
            ReadOnlySpan<byte> body = data.Slice(offset, chunkLength);

            switch (chunkType)
            {
                case "IHDR":
                    if (body.Length < 13)
                        throw new InvalidDataException("IHDR chunk too short.");
                    width = BinaryPrimitives.ReadInt32BigEndian(body.Slice(0));
                    height = BinaryPrimitives.ReadInt32BigEndian(body.Slice(4));
                    bitDepth = body[8];
                    colorType = body[9];
                    int compression = body[10];
                    int filter = body[11];
                    interlace = body[12];
                    if (compression != 0)
                        throw new NotSupportedException($"PNG compression method {compression} not supported (only DEFLATE=0).");
                    if (filter != 0)
                        throw new NotSupportedException($"PNG filter method {filter} not supported (only 0).");
                    if (interlace != 0)
                        throw new NotSupportedException("Adam7 interlaced PNGs are not supported; save the image again without interlacing (or send it as a JPEG).");
                    if (colorType != 0 && colorType != 2 && colorType != 3 && colorType != 4 && colorType != 6)
                        throw new NotSupportedException($"PNG color type {colorType} not supported (use grey=0, RGB=2, palette=3, grey+alpha=4 or RGBA=6).");
                    // A palette image packs indices of 1, 2, 4 or 8 bits; every other type is 8 bits a channel.
                    if (colorType == 3 ? bitDepth is not (1 or 2 or 4 or 8) : bitDepth != 8)
                        throw new NotSupportedException($"PNG bit depth {bitDepth} not supported for color type {colorType} (8-bit channels; palette images 1, 2, 4 or 8 bits).");
                    break;
                case "IDAT":
                    idatChunks.Add(body.ToArray());
                    break;
                case "PLTE":
                    palette = body.ToArray();
                    break;
                case "tRNS":
                    transparency = body.ToArray();
                    break;
                case "eXIf":
                    exif = body.ToArray();
                    break;
                case "IEND":
                    goto EndLoop;
                // All other chunks (tEXt, pHYs, gAMA, sRGB, etc.) ignored.
            }

            offset += chunkLength + 4; // chunk body + CRC32 we don't verify
        }
        EndLoop:

        if (width <= 0 || height <= 0 || colorType < 0)
            throw new InvalidDataException("PNG is missing or has invalid IHDR.");
        if (idatChunks.Count == 0)
            throw new InvalidDataException("PNG has no IDAT chunks.");

        // Concatenate IDAT data, then DEFLATE-decompress. The IDAT chunks together form a single
        // zlib stream (zlib = 2-byte header + DEFLATE + 4-byte Adler32). We skip the 2-byte zlib
        // header to feed the raw DEFLATE body into .NET's DeflateStream.
        int totalCompressed = 0;
        foreach (byte[] chunk in idatChunks) totalCompressed += chunk.Length;
        byte[] compressed = new byte[totalCompressed];
        int writeOffset = 0;
        foreach (byte[] chunk in idatChunks)
        {
            Buffer.BlockCopy(chunk, 0, compressed, writeOffset, chunk.Length);
            writeOffset += chunk.Length;
        }

        // Strip zlib 2-byte header (CMF + FLG).
        ReadOnlySpan<byte> deflated = compressed.AsSpan(2);
        // Output stride = 1 (filter byte) + bytes per scanline.
        int channelsIn = colorType switch { 0 => 1, 2 => 3, 3 => 1, 4 => 2, _ => 4 };
        int bytesPerPixel = channelsIn; // 8-bit per channel; the filters step by whole bytes, so a packed palette row steps by one.
        long scanlineLength = colorType == 3 ? ((long)width * bitDepth + 7) / 8 : (long)width * bytesPerPixel;
        long expectedBytes = (1L + scanlineLength) * height;
        if (expectedBytes > int.MaxValue || (long)width * height * 3 > int.MaxValue)
            throw new InvalidDataException($"PNG dimensions {width} x {height} are too large to decode.");
        int scanlineBytes = (int)scanlineLength;
        if (colorType == 3 && palette is not { Length: >= 3 })
            throw new InvalidDataException("A palette PNG has no PLTE chunk.");
        int expected = (int)expectedBytes;

        // Inflate at most one byte past what the header promises, so a stream that expands far beyond its dimensions (a deflate bomb)
        // is refused without being held in memory.
        byte[] decompressed;
        using (MemoryStream ms = new(deflated.ToArray()))
        using (DeflateStream df = new(ms, CompressionMode.Decompress))
        // Presized to what the header promises so it does not grow by doubling, but only up to 64 MiB: a header can promise far more than the data holds.
        using (MemoryStream output = new(Math.Min(expected + 1, 64 << 20)))
        {
            byte[] block = new byte[81920];
            int read;
            while (output.Length <= expected && (read = df.Read(block, 0, (int)Math.Min(block.Length, expected + 1L - output.Length))) > 0)
                output.Write(block, 0, read);
            decompressed = output.ToArray();
        }
        if (decompressed.Length != expected)
            throw new InvalidDataException($"PNG decompressed data is {decompressed.Length} bytes; expected {expected}.");

        // Reverse per-scanline filtering and write to an HWC RGB output buffer simultaneously.
        // The filtering algorithms reference the previously-decoded scanline ("up") and the
        // previously-decoded pixel of the current scanline ("left") so we walk scanline by scanline.
        byte[] rawScanline = new byte[scanlineBytes]; // filter-undone current row
        byte[] prevScanline = new byte[scanlineBytes]; // filter-undone previous row
        byte[] rgb = new byte[width * height * 3];
        int[]? colorKey = colorType == 2 ? ReadColorKey(transparency) : null;
        // A grey tRNS chunk is one 16-bit sample: the grey level that is fully transparent.
        int greyKey = colorType == 0 && transparency is { Length: >= 2 } ? BinaryPrimitives.ReadUInt16BigEndian(transparency) : -1;
        // A palette entry past the tRNS chunk's length is opaque; an image with no tRNS chunk has no alpha plane.
        byte[]? alpha = colorType is 4 or 6 || colorKey is not null || greyKey >= 0 || (colorType == 3 && transparency is { Length: > 0 })
            ? new byte[width * height] : null;

        int srcOffset = 0;
        for (int y = 0; y < height; y++)
        {
            byte filterType = decompressed[srcOffset];
            srcOffset++;
            UnfilterScanline(filterType, decompressed.AsSpan(srcOffset, scanlineBytes), prevScanline, rawScanline, bytesPerPixel);
            srcOffset += scanlineBytes;

            int outBase = y * width * 3;
            if (colorType == 2)
            {
                Buffer.BlockCopy(rawScanline, 0, rgb, outBase, scanlineBytes);
                if (colorKey is not null)
                {
                    for (int x = 0; x < width; x++)
                    {
                        int inOff = x * 3;
                        bool keyed = rawScanline[inOff] == colorKey[0] && rawScanline[inOff + 1] == colorKey[1]
                            && rawScanline[inOff + 2] == colorKey[2];
                        alpha![y * width + x] = keyed ? (byte)0 : (byte)255;
                    }
                }
            }
            else if (colorType == 3)
            {
                int entries = palette!.Length / 3;
                int mask = (1 << bitDepth) - 1;
                for (int x = 0; x < width; x++)
                {
                    int bit = x * bitDepth;
                    int index = (rawScanline[bit >> 3] >> (8 - bitDepth - (bit & 7))) & mask;
                    if (index >= entries)
                        throw new InvalidDataException($"PNG palette index {index} is past the {entries}-entry palette.");
                    int outOff = outBase + x * 3;
                    rgb[outOff + 0] = palette[index * 3];
                    rgb[outOff + 1] = palette[index * 3 + 1];
                    rgb[outOff + 2] = palette[index * 3 + 2];
                    if (alpha is not null) alpha[y * width + x] = index < transparency!.Length ? transparency[index] : (byte)255;
                }
            }
            else if (colorType is 0 or 4)
            {
                for (int x = 0; x < width; x++)
                {
                    int inOff = x * channelsIn;
                    int outOff = outBase + x * 3;
                    byte grey = rawScanline[inOff];
                    rgb[outOff + 0] = grey;
                    rgb[outOff + 1] = grey;
                    rgb[outOff + 2] = grey;
                    if (colorType == 4) alpha![y * width + x] = rawScanline[inOff + 1];
                    else if (greyKey >= 0) alpha![y * width + x] = grey == greyKey ? (byte)0 : (byte)255;
                }
            }
            else
            {
                for (int x = 0; x < width; x++)
                {
                    int inOff = x * 4;
                    int outOff = outBase + x * 3;
                    rgb[outOff + 0] = rawScanline[inOff + 0];
                    rgb[outOff + 1] = rawScanline[inOff + 1];
                    rgb[outOff + 2] = rawScanline[inOff + 2];
                    alpha![y * width + x] = rawScanline[inOff + 3];
                }
            }

            // Rotate buffers: this scanline becomes the previous one for the next iteration.
            (rawScanline, prevScanline) = (prevScanline, rawScanline);
        }

        int orientation = ExifOrientation.ReadTiff(exif);
        if (applyOrientation && orientation != ExifOrientation.Upright)
        {
            (rgb, alpha, width, height) = ExifOrientation.Apply(rgb, alpha, width, height, orientation);
        }

        return new DecodedPng(rgb, alpha, width, height, orientation, applyOrientation && orientation != ExifOrientation.Upright);
    }

    /// <summary>The three 8-bit colour-key samples of an RGB <c>tRNS</c> chunk, or null when there is none.</summary>
    private static int[]? ReadColorKey(byte[]? transparency)
    {
        if (transparency is not { Length: >= 6 })
            return null;
        return
        [
            BinaryPrimitives.ReadUInt16BigEndian(transparency.AsSpan(0)),
            BinaryPrimitives.ReadUInt16BigEndian(transparency.AsSpan(2)),
            BinaryPrimitives.ReadUInt16BigEndian(transparency.AsSpan(4)),
        ];
    }

    private static void UnfilterScanline(byte filterType, ReadOnlySpan<byte> filtered, byte[] prev, byte[] output, int bpp)
    {
        // PNG filter types: 0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth.
        // For each: x is the current byte, a is the byte bpp positions to the left in the same
        // scanline (0 if past the start), b is the byte directly above (in prev scanline), c is
        // the byte above-and-left (0 if past the start).
        switch (filterType)
        {
            case 0: // None
                filtered.CopyTo(output);
                return;
            case 1: // Sub: x + a
                for (int i = 0; i < filtered.Length; i++)
                {
                    byte a = i >= bpp ? output[i - bpp] : (byte)0;
                    output[i] = (byte)(filtered[i] + a);
                }
                return;
            case 2: // Up: x + b
                for (int i = 0; i < filtered.Length; i++)
                    output[i] = (byte)(filtered[i] + prev[i]);
                return;
            case 3: // Average: x + (a + b) / 2
                for (int i = 0; i < filtered.Length; i++)
                {
                    byte a = i >= bpp ? output[i - bpp] : (byte)0;
                    byte b = prev[i];
                    output[i] = (byte)(filtered[i] + (a + b) / 2);
                }
                return;
            case 4: // Paeth: x + Paeth(a, b, c)
                for (int i = 0; i < filtered.Length; i++)
                {
                    byte a = i >= bpp ? output[i - bpp] : (byte)0;
                    byte b = prev[i];
                    byte c = i >= bpp ? prev[i - bpp] : (byte)0;
                    output[i] = (byte)(filtered[i] + PaethPredictor(a, b, c));
                }
                return;
            default:
                throw new NotSupportedException($"Unknown PNG filter type {filterType}.");
        }
    }

    /// <summary>The Paeth predictor — picks the neighbor (a, b, or c) closest to <c>a + b - c</c>.</summary>
    private static byte PaethPredictor(byte a, byte b, byte c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        if (pb <= pc) return b;
        return c;
    }
}
