namespace HartsyInference.LLM.Grounding;

/// <summary>Picks a screen point from per-patch scores: the best patch of the whole frame first, then a soft argmax around it, in the zoomed crop
/// when the crop covers that patch. Patches are the image slots only, in prefix order.</summary>
public static class PatchPointerDecoder
{
    private const float NeighbourhoodPatches = 1.5f;

    /// <summary>The pointer (x, y in the unit square) for <paramref name="scores"/> over <c>n</c> patches.</summary>
    /// <param name="scores">One score per patch.</param>
    /// <param name="centres">Patch centres, <c>[n, 2]</c>.</param>
    /// <param name="sizes">Patch sizes, <c>[n, 2]</c>.</param>
    /// <param name="isCrop">Whether each patch belongs to the zoomed crop.</param>
    public static (float X, float Y) Decode(
        ReadOnlySpan<float> scores, ReadOnlySpan<float> centres, ReadOnlySpan<float> sizes, ReadOnlySpan<bool> isCrop)
    {
        int n = scores.Length;
        if (n == 0 || centres.Length != 2 * n || sizes.Length != 2 * n || isCrop.Length != n)
        {
            throw new ArgumentException("Scores, centres, sizes and crop flags must describe the same patches.");
        }
        for (int i = 0; i < n; i++)
        {
            if (!float.IsFinite(scores[i]))
            {
                throw new ArgumentException($"Patch score {i} is not finite.", nameof(scores));
            }
        }
        bool[] full = new bool[n];
        int best = -1;
        for (int i = 0; i < n; i++)
        {
            full[i] = !isCrop[i];
            if (full[i] && (best < 0 || scores[i] > scores[best]))
            {
                best = i;
            }
        }
        if (best < 0)
        {
            throw new ArgumentException("The pointer needs the whole frame among the patches.");
        }
        float cx = centres[2 * best], cy = centres[(2 * best) + 1], sx = sizes[2 * best], sy = sizes[(2 * best) + 1];
        bool[] nearby = new bool[n];
        bool anyNearby = false;
        for (int i = 0; i < n; i++)
        {
            nearby[i] = isCrop[i] && Near(centres, i, cx, cy, sx, sy);
            anyNearby |= nearby[i];
        }
        bool[] mask = CoveredByCrop(centres, sizes, isCrop, cx, cy) && anyNearby ? nearby : full;
        return SoftArgmax(scores, centres, sizes, mask);
    }

    private static bool CoveredByCrop(ReadOnlySpan<float> centres, ReadOnlySpan<float> sizes, ReadOnlySpan<bool> isCrop, float cx, float cy)
    {
        float lowX = float.PositiveInfinity, lowY = float.PositiveInfinity, highX = float.NegativeInfinity, highY = float.NegativeInfinity;
        for (int i = 0; i < isCrop.Length; i++)
        {
            if (!isCrop[i])
            {
                continue;
            }
            float halfX = sizes[2 * i] / 2f, halfY = sizes[(2 * i) + 1] / 2f;
            lowX = Math.Min(lowX, centres[2 * i] - halfX);
            lowY = Math.Min(lowY, centres[(2 * i) + 1] - halfY);
            highX = Math.Max(highX, centres[2 * i] + halfX);
            highY = Math.Max(highY, centres[(2 * i) + 1] + halfY);
        }
        return cx >= lowX && cx < highX && cy >= lowY && cy < highY;
    }

    private static (float X, float Y) SoftArgmax(ReadOnlySpan<float> scores, ReadOnlySpan<float> centres, ReadOnlySpan<float> sizes, bool[] mask)
    {
        int best = -1;
        for (int i = 0; i < scores.Length; i++)
        {
            if (mask[i] && (best < 0 || scores[i] > scores[best]))
            {
                best = i;
            }
        }
        float cx = centres[2 * best], cy = centres[(2 * best) + 1], sx = sizes[2 * best], sy = sizes[(2 * best) + 1];
        double top = scores[best], total = 0, x = 0, y = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            if (mask[i] && sizes[2 * i] == sx && sizes[(2 * i) + 1] == sy && Near(centres, i, cx, cy, sx, sy))
            {
                double weight = Math.Exp(scores[i] - top);
                total += weight;
                x += weight * centres[2 * i];
                y += weight * centres[(2 * i) + 1];
            }
        }
        return ((float)(x / total), (float)(y / total));
    }

    private static bool Near(ReadOnlySpan<float> centres, int patch, float cx, float cy, float sx, float sy) =>
        MathF.Abs(centres[2 * patch] - cx) <= NeighbourhoodPatches * sx && MathF.Abs(centres[(2 * patch) + 1] - cy) <= NeighbourhoodPatches * sy;
}
