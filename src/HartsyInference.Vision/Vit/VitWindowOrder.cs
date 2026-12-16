namespace HartsyInference.Vision.Vit;

/// <summary>Row permutations that move a token grid between row-major and window-major order, for ViTDet-style window attention. A grid that
/// is not a whole number of windows is padded on the bottom and right; the padded cells have a window-major row but no real token.</summary>
public static class VitWindowOrder
{
    /// <summary>Window-major order of a grid padded to whole windows.</summary>
    /// <param name="gridH">Real grid rows.</param>
    /// <param name="gridW">Real grid columns.</param>
    /// <param name="paddedW">Padded grid columns (a multiple of <paramref name="window"/>, at least <paramref name="gridW"/>).</param>
    /// <param name="window">Window edge.</param>
    /// <returns><c>Gather[i]</c>: the padded-grid row (row-major, <paramref name="paddedW"/> wide) of window-major row <c>i</c>.
    /// <c>Back[r]</c>: the window-major row of real token <c>r</c> (row-major over the real grid).</returns>
    public static (int[] Gather, int[] Back) Indices(int gridH, int gridW, int paddedW, int window)
    {
        if (gridH <= 0 || gridW <= 0 || window <= 0 || paddedW < gridW || paddedW % window != 0)
            throw new ArgumentException($"Grid {gridH}x{gridW}, padded width {paddedW} and window {window} do not describe a padded grid.");
        int paddedH = (gridH + window - 1) / window * window;
        int windowsAcross = paddedW / window;
        int windowsDown = paddedH / window;
        int[] gather = new int[paddedH * paddedW];
        int[] back = new int[gridH * gridW];
        int i = 0;
        for (int wy = 0; wy < windowsDown; wy++)
        {
            for (int wx = 0; wx < windowsAcross; wx++)
            {
                for (int iy = 0; iy < window; iy++)
                {
                    for (int ix = 0; ix < window; ix++, i++)
                    {
                        int y = wy * window + iy, x = wx * window + ix;
                        gather[i] = y * paddedW + x;
                        if (y < gridH && x < gridW) back[y * gridW + x] = i;
                    }
                }
            }
        }

        return (gather, back);
    }
}
