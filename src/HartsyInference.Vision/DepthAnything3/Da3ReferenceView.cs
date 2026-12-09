namespace HartsyInference.Vision.DepthAnything3;

/// <summary>How the reference view is chosen when three or more views run together (upstream <c>ref_view_strategy</c>).</summary>
public enum Da3ReferenceStrategy
{
    /// <summary>The view whose CLS token balances similarity to the others, norm and variance (upstream's default).</summary>
    SaddleBalanced,

    /// <summary>The view with the widest range of similarities to the others.</summary>
    SaddleSimRange,

    /// <summary>The first view.</summary>
    First,

    /// <summary>The view in the middle of the list.</summary>
    Middle,
}

/// <summary>Upstream's <c>reference_view_selector</c>: picks the view moved to position 0 before the alternating blocks start, and orders the views for it and back.</summary>
internal static class Da3ReferenceView
{
    /// <summary>Views from which a reference is chosen; with fewer, view 0 is the reference by position (upstream <c>THRESH_FOR_REF_SELECTION</c>).</summary>
    public const int MinViews = 3;

    /// <summary>The reference view for the CLS tokens <paramref name="cls"/> (<c>[views, width]</c>, row-major) of the views.</summary>
    public static int Select(float[] cls, int views, int width, Da3ReferenceStrategy strategy)
    {
        if (views <= 1 || strategy == Da3ReferenceStrategy.First) return 0;
        if (strategy == Da3ReferenceStrategy.Middle) return views / 2;

        double[] norm = new double[views];
        double[][] unit = new double[views][];
        for (int v = 0; v < views; v++)
        {
            double sum = 0;
            for (int c = 0; c < width; c++) sum += (double)cls[v * width + c] * cls[v * width + c];
            norm[v] = Math.Sqrt(sum);
            unit[v] = new double[width];
            for (int c = 0; c < width; c++) unit[v][c] = cls[v * width + c] / norm[v];
        }

        // Upstream's sim_no_diag: the cosine similarity to every view with 1 taken off the diagonal, so a view's own entry is 0.
        double[,] similarity = new double[views, views];
        for (int a = 0; a < views; a++)
            for (int b = 0; b < views; b++)
            {
                double dot = 0;
                for (int c = 0; c < width; c++) dot += unit[a][c] * unit[b][c];
                similarity[a, b] = dot - (a == b ? 1.0 : 0.0);
            }

        if (strategy == Da3ReferenceStrategy.SaddleSimRange)
        {
            int best = 0;
            double bestRange = double.NegativeInfinity;
            for (int a = 0; a < views; a++)
            {
                double max = double.NegativeInfinity, min = double.PositiveInfinity;
                for (int b = 0; b < views; b++)
                {
                    max = Math.Max(max, similarity[a, b]);
                    min = Math.Min(min, similarity[a, b]);
                }
                if (max - min > bestRange)
                {
                    bestRange = max - min;
                    best = a;
                }
            }
            return best;
        }

        double[] score = new double[views], variance = new double[views];
        for (int a = 0; a < views; a++)
        {
            double sum = 0;
            for (int b = 0; b < views; b++) sum += similarity[a, b];
            score[a] = sum / (views - 1);

            double mean = unit[a].Average(), squares = 0;
            foreach (double value in unit[a]) squares += (value - mean) * (value - mean);
            variance[a] = squares / (width - 1);   // torch's var() is the unbiased one
        }
        double[] similarityNorm = MinMax(score), normNorm = MinMax(norm), varianceNorm = MinMax(variance);
        int chosen = 0;
        double lowest = double.PositiveInfinity;
        for (int a = 0; a < views; a++)
        {
            double balance = Math.Abs(similarityNorm[a] - 0.5) + Math.Abs(normNorm[a] - 0.5) + Math.Abs(varianceNorm[a] - 0.5);
            if (balance < lowest)
            {
                lowest = balance;
                chosen = a;
            }
        }
        return chosen;
    }

    /// <summary>The view at each position once <paramref name="reference"/> is moved to the front and the others keep their order.</summary>
    public static int[] Order(int views, int reference)
    {
        int[] order = new int[views];
        for (int position = 0; position < views; position++)
            order[position] = position == 0 ? reference : position <= reference ? position - 1 : position;
        return order;
    }

    /// <summary>The position each view holds after <see cref="Order"/>: the order that puts the views back.</summary>
    public static int[] Restore(int views, int reference)
    {
        int[] restore = new int[views];
        for (int view = 0; view < views; view++)
            restore[view] = view < reference ? view + 1 : view == reference ? 0 : view;
        return restore;
    }

    private static double[] MinMax(double[] values)
    {
        double min = values.Min(), max = values.Max();
        return [.. values.Select(v => (v - min) / (max - min + 1e-8))];
    }
}
