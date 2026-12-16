namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Turns the step expert's gesture scores and the pointer into the rows of one step. A gesture that needs the left button up (right click,
/// scroll) cannot be chosen while it is held.</summary>
public static class DexterStepDecoder
{
    private const int SecondPressRow = 2;

    /// <summary>The step for <paramref name="logits"/> (one per <see cref="DexterGesture"/>) and the pointer <paramref name="x"/>,
    /// <paramref name="y"/>.</summary>
    /// <param name="leftHeld">Whether the newest history row has the left button down.</param>
    /// <param name="rows">Rows the step plays; at least 4 so a double click fits.</param>
    public static DexterStep Decode(DexterActionCoordinates coordinates, float x, float y, ReadOnlySpan<float> logits, bool leftHeld,
        int rows, int screenWidth, int screenHeight)
    {
        ArgumentNullException.ThrowIfNull(coordinates);
        if (logits.Length != Enum.GetValues<DexterGesture>().Length)
        {
            throw new ArgumentException("The step expert scores seven gestures.", nameof(logits));
        }
        if (rows < SecondPressRow + 2)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), rows, "A double click needs at least 4 rows.");
        }
        if (!float.IsFinite(x) || !float.IsFinite(y))
        {
            throw new ArgumentException("The pointer must be finite.");
        }
        foreach (float logit in logits)
        {
            if (!float.IsFinite(logit))
            {
                throw new ArgumentException("Gesture scores must be finite, masked or not.", nameof(logits));
            }
        }
        DexterGesture gesture = Choose(logits, leftHeld);
        (float cx, float cy) = coordinates.RoundTripToUnit(
            (2f * Math.Clamp(x, 0f, 1f)) - 1f, (2f * Math.Clamp(y, 0f, 1f)) - 1f, screenWidth, screenHeight);
        float[] result = new float[rows * DexterConfig.ActionDim];
        bool leftFree = gesture is DexterGesture.RightClick or DexterGesture.ScrollUp or DexterGesture.ScrollDown;
        for (int row = 0; row < rows; row++)
        {
            bool first = row == 0;
            bool left = (gesture == DexterGesture.Hold || (first && (gesture != DexterGesture.Up || leftHeld))
                || (gesture == DexterGesture.DoubleClick && row == SecondPressRow)) && !leftFree;
            bool right = gesture == DexterGesture.RightClick && first;
            int at = row * DexterConfig.ActionDim;
            result[at] = cx;
            result[at + 1] = cy;
            result[at + 2] = left ? 1f : 0f;
            result[at + 3] = right ? 1f : 0f;
            result[at + 4] = first && gesture == DexterGesture.ScrollUp ? 1f : first && gesture == DexterGesture.ScrollDown ? -1f : 0f;
        }
        return new DexterStep(gesture, result);
    }

    private static DexterGesture Choose(ReadOnlySpan<float> logits, bool leftHeld)
    {
        int best = -1;
        for (int i = 0; i < logits.Length; i++)
        {
            DexterGesture gesture = (DexterGesture)i;
            if (leftHeld && gesture is DexterGesture.RightClick or DexterGesture.ScrollUp or DexterGesture.ScrollDown)
            {
                continue;
            }
            if (best < 0 || logits[i] > logits[best])
            {
                best = i;
            }
        }
        return (DexterGesture)best;
    }
}
