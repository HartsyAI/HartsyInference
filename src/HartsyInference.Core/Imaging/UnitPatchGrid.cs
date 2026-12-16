namespace HartsyInference.Core.Imaging;

/// <summary>Where the patches of an image grid lie inside a box of the unit square, and which patch a point falls in. The unit square is
/// the whole frame: x and y run from 0 to 1.</summary>
public static class UnitPatchGrid
{
    /// <summary>Fills <paramref name="centres"/> and <paramref name="sizes"/> (<c>[rows * cols, 2]</c>, x then y, row-major patches) for a grid
    /// over <paramref name="box"/> (x, y, width, height in unit coordinates).</summary>
    public static void Fill(int rows, int cols, ReadOnlySpan<float> box, Span<float> centres, Span<float> sizes)
    {
        if (rows <= 0 || cols <= 0 || box.Length != 4)
        {
            throw new ArgumentException("A patch grid needs positive sizes and a four-value box.");
        }
        if (centres.Length != 2 * rows * cols || sizes.Length != 2 * rows * cols)
        {
            throw new ArgumentException("Centres and sizes hold two values per patch.");
        }
        float sizeX = box[2] / cols, sizeY = box[3] / rows;
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                int i = (r * cols) + c;
                centres[2 * i] = box[0] + ((c + 0.5f) * sizeX);
                centres[(2 * i) + 1] = box[1] + ((r + 0.5f) * sizeY);
                sizes[2 * i] = sizeX;
                sizes[(2 * i) + 1] = sizeY;
            }
        }
    }

    /// <summary>The patch of a <paramref name="rows"/> x <paramref name="cols"/> grid over the whole unit square that holds the point (x, y),
    /// clamped to the grid.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The grid is empty or the point is not finite.</exception>
    public static (int Row, int Col) PatchUnder(float x, float y, int rows, int cols)
    {
        if (rows <= 0 || cols <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), "A patch grid needs positive sizes.");
        }
        if (!float.IsFinite(x) || !float.IsFinite(y))
        {
            throw new ArgumentOutOfRangeException(nameof(x), "The point must be finite.");
        }
        int col = Math.Min((int)MathF.Floor(Math.Clamp(x, 0f, 1f) * cols), cols - 1);
        int row = Math.Min((int)MathF.Floor(Math.Clamp(y, 0f, 1f) * rows), rows - 1);
        return (row, col);
    }
}
