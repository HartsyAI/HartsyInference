namespace HartsyInference.Core.Imaging;

/// <summary>A square window that follows a cursor over a frame and is held inside it, as the crop a model reads beside the whole frame. A window
/// larger than the frame is held to overlap it, and the part outside reads as black. The centre rounds half to even, as Python's
/// <c>round</c> does.</summary>
public static class CursorWindow
{
    /// <summary>The window's top-left corner in source pixels, for a cursor at (<paramref name="cursorX"/>, <paramref name="cursorY"/>) in
    /// the unit square.</summary>
    /// <exception cref="ArgumentException">The cursor is not finite.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The frame or the window has no size.</exception>
    public static (int X, int Y) Origin(float cursorX, float cursorY, int frameWidth, int frameHeight, int window)
    {
        if (!float.IsFinite(cursorX) || !float.IsFinite(cursorY))
        {
            throw new ArgumentException("The window cursor must be finite.");
        }
        if (frameWidth < 1 || frameHeight < 1 || window < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(window), "The frame and the window need positive sizes.");
        }
        float centreX = MathF.Round(cursorX * frameWidth, MidpointRounding.ToEven);
        float centreY = MathF.Round(cursorY * frameHeight, MidpointRounding.ToEven);
        return (Place(centreX, window, frameWidth), Place(centreY, window, frameHeight));
    }

    /// <summary>The window as <c>[x, y, width, height]</c> in the unit square of the frame.</summary>
    public static float[] Box(float cursorX, float cursorY, int frameWidth, int frameHeight, int window)
    {
        (int x, int y) = Origin(cursorX, cursorY, frameWidth, frameHeight, window);
        return [x / (float)frameWidth, y / (float)frameHeight, window / (float)frameWidth, window / (float)frameHeight];
    }

    private static int Place(float centre, int window, int extent)
    {
        int slack = extent - window;
        int low = Math.Min(slack, 0), high = Math.Max(slack, 0);
        // The centre is clamped as a float first: a cursor far outside the frame would overflow the integer cast.
        float start = Math.Clamp(centre - (window / 2), low, high);
        return (int)start;
    }
}
