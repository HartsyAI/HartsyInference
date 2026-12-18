using HartsyInference.Core.Imaging;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The picture work Dexter-1 does on a screen capture before the vision tower reads it, on 8-bit pixels as the checkpoint's own code
/// does it: the frame is resized to the processor's grid with an antialiased bilinear filter that rounds to 8 bits, and the fovea is cut from the
/// frame at its own resolution (black where the window leaves the frame) and then resized to the render size the same way. Interleaved RGB,
/// <c>[height, width, 3]</c>, throughout; <see cref="ToPlanarUnit"/> gives the planar float picture the tower's processor takes.</summary>
public static class DexterScreenFrames
{
    private const int Channels = 3;

    /// <summary>The frame at <paramref name="gridWidth"/> x <paramref name="gridHeight"/>; the same pixels when it is already that size.</summary>
    public static byte[] ResizeNative(ReadOnlySpan<byte> rgb, int width, int height, int gridWidth, int gridHeight)
    {
        CheckFrame(rgb, width, height);
        if (gridWidth < 1 || gridHeight < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(gridWidth), "The grid needs a positive size.");
        }
        if (width == gridWidth && height == gridHeight)
        {
            return rgb.ToArray();
        }
        byte[] resized = new byte[gridWidth * gridHeight * Channels];
        Resample.BilinearPil8(rgb, width, height, Channels, resized, gridWidth, gridHeight);
        return resized;
    }

    /// <summary>The zoomed picture around the cursor, <paramref name="renderPixels"/> square, and its window in the unit square of the frame
    /// as <c>[x, y, width, height]</c>. The window is <paramref name="cropPixels"/> square on the frame's own pixels.</summary>
    /// <param name="cursorX">The cursor in the unit square of the frame.</param>
    /// <param name="cursorY">The cursor in the unit square of the frame.</param>
    public static (byte[] Image, float[] Box) RenderFovea(
        ReadOnlySpan<byte> rgb, int width, int height, float cursorX, float cursorY, int cropPixels, int renderPixels)
    {
        CheckFrame(rgb, width, height);
        if (cropPixels < 1 || renderPixels < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(cropPixels), "The crop and the render size need positive sizes.");
        }
        (int originX, int originY) = CursorWindow.Origin(cursorX, cursorY, width, height, cropPixels);
        float[] box = CursorWindow.Box(cursorX, cursorY, width, height, cropPixels);
        byte[] crop = new byte[cropPixels * cropPixels * Channels];
        int fromX = Math.Max(originX, 0), toX = Math.Min(originX + cropPixels, width);
        int fromY = Math.Max(originY, 0), toY = Math.Min(originY + cropPixels, height);
        for (int y = fromY; y < toY; y++)
        {
            rgb.Slice(((y * width) + fromX) * Channels, (toX - fromX) * Channels)
                .CopyTo(crop.AsSpan((((y - originY) * cropPixels) + (fromX - originX)) * Channels));
        }
        if (cropPixels == renderPixels)
        {
            return (crop, box);
        }
        byte[] image = new byte[renderPixels * renderPixels * Channels];
        Resample.BilinearPil8(crop, cropPixels, cropPixels, Channels, image, renderPixels, renderPixels);
        return (image, box);
    }

    /// <summary>The picture as planar float in [0, 1] (<c>[3, height, width]</c>), the layout the tower's processor takes.</summary>
    public static float[] ToPlanarUnit(ReadOnlySpan<byte> rgb, int width, int height)
    {
        CheckFrame(rgb, width, height);
        int plane = width * height;
        float[] values = new float[plane * Channels];
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < Channels; c++)
            {
                values[(c * plane) + i] = rgb[(i * Channels) + c] / 255f;
            }
        }
        return values;
    }

    private static void CheckFrame(ReadOnlySpan<byte> rgb, int width, int height)
    {
        if (width < 1 || height < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(width), "The frame needs a positive size.");
        }
        if (rgb.Length != width * height * Channels)
        {
            throw new ArgumentException($"A {width}x{height} RGB frame has {width * height * Channels} bytes, not {rgb.Length}.", nameof(rgb));
        }
    }
}
