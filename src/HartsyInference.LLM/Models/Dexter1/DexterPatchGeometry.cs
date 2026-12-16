namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Where the patches of an image grid lie in the unit square of the frame, and which patch a point falls in.</summary>
internal static class DexterPatchGeometry
{
    /// <summary>Fills <paramref name="centres"/> and <paramref name="sizes"/> (<c>[rows * cols, 2]</c>, x then y, row-major patches) for a grid
    /// over <paramref name="box"/> (x, y, width, height in unit coordinates).</summary>
    public static void Fill(int rows, int cols, ReadOnlySpan<float> box, Span<float> centres, Span<float> sizes)
    {
        if (rows <= 0 || cols <= 0 || box.Length != 4)
        {
            throw new ArgumentException("A patch grid needs positive sizes and a four-value box.");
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

    /// <summary>The patch of a <paramref name="rows"/> x <paramref name="cols"/> grid that holds the point (x, y), clamped to the grid.</summary>
    public static (int Row, int Col) PatchUnder(float x, float y, int rows, int cols)
    {
        if (rows <= 0 || cols <= 0)
        {
            throw new ArgumentException("A patch grid needs positive sizes.");
        }
        int col = Math.Min((int)MathF.Floor(Math.Clamp(x, 0f, 1f) * cols), cols - 1);
        int row = Math.Min((int)MathF.Floor(Math.Clamp(y, 0f, 1f) * rows), rows - 1);
        return (row, col);
    }
}
