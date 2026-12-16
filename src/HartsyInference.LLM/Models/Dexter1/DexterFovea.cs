namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The square crop around the cursor that the model reads beside the whole frame: where it sits, so the crop can be cut and the layout can
/// place its patches. The window follows the cursor and is held inside the frame; a window larger than the frame is held to overlap it, and the
/// part outside reads as black.</summary>
public static class DexterFovea
{
    /// <summary>The window's top-left corner in source pixels, for a cursor at (<paramref name="cursorX"/>, <paramref name="cursorY"/>) in the unit square.</summary>
    public static (int X, int Y) Origin(float cursorX, float cursorY, int frameWidth, int frameHeight, int window)
    {
        if (!float.IsFinite(cursorX) || !float.IsFinite(cursorY))
        {
            throw new ArgumentException("The crop cursor must be finite.");
        }
        if (frameWidth < 1 || frameHeight < 1 || window < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(window), "The frame and the window need positive sizes.");
        }
        int centreX = (int)MathF.Round(cursorX * frameWidth, MidpointRounding.ToEven);
        int centreY = (int)MathF.Round(cursorY * frameHeight, MidpointRounding.ToEven);
        return (Place(centreX, window, frameWidth), Place(centreY, window, frameHeight));
    }

    /// <summary>The window as <c>[x, y, width, height]</c> in the unit square of the frame, the layout's crop box.</summary>
    public static float[] Box(float cursorX, float cursorY, int frameWidth, int frameHeight, int window)
    {
        (int x, int y) = Origin(cursorX, cursorY, frameWidth, frameHeight, window);
        return [x / (float)frameWidth, y / (float)frameHeight, window / (float)frameWidth, window / (float)frameHeight];
    }

    private static int Place(int centre, int window, int extent)
    {
        int slack = extent - window;
        int low = Math.Min(slack, 0), high = Math.Max(slack, 0);
        return Math.Clamp(centre - (window / 2), low, high);
    }
}
