namespace HartsyInference.Diffusion.Schedulers;

/// <summary>Sampling grid and mean-velocity projection weights of the PixRenderer streaming checkpoint.</summary>
internal static class PixRendererSchedule
{
    internal const int BasisCount = 128;
    private const int Shift = 5;
    private const double Gap = 1.0 / (BasisCount - 1);

    /// <summary>Returns noise fractions, including both endpoints. Only continuation blocks can use three steps.</summary>
    internal static float[] Times(bool fastContinuation)
    {
        int steps = fastContinuation ? 3 : 4;
        float[] grid = new float[steps + 1];
        for (int step = 0; step < steps; step++)
        {
            float raw = (float)(1.0 - step / (steps - 1 + 0.1));
            grid[step] = Shift * raw / (1 + (Shift - 1) * raw);
        }
        return grid;
    }

    /// <summary>Average the triangular bases over a descending interval in model time, from 1000 to zero.</summary>
    internal static void Coefficients(float start, float end, Span<float> weights)
    {
        if (!(start >= 0 && start <= 1000))
            throw new ArgumentOutOfRangeException(nameof(start));
        if (!(end >= 0 && end <= start))
            throw new ArgumentOutOfRangeException(nameof(end));
        if (weights.Length != BasisCount)
            throw new ArgumentException($"Expected {BasisCount} projection weights.", nameof(weights));

        double a = Progress(start);
        double b = Progress(end);
        double mass = Shift * (b - a) / (Denominator(a) * Denominator(b));
        for (int index = 0; index < weights.Length; index++)
        {
            double center = index / (double)(BasisCount - 1);
            if (b - a < 1e-6)
            {
                weights[index] = Math.Max(0, 1 - Math.Abs((float)a - (float)center) * (BasisCount - 1));
                continue;
            }
            double rise = Integral(Math.Max(a, center - Gap), Math.Min(b, center), center, BasisCount - 1);
            double fall = Integral(Math.Max(a, center), Math.Min(b, center + Gap), center, 1 - BasisCount);
            weights[index] = (float)((rise + fall) / mass);
        }
    }

    private static double Progress(float time)
    {
        double sigma = time / 1000.0;
        return 1 - sigma / (Shift - (Shift - 1) * sigma);
    }

    private static double Denominator(double progress) => 1 + (Shift - 1) * (1 - progress);

    private static double Integral(double left, double right, double center, int slope)
    {
        if (right <= left)
            return 0;
        double length = right - left;
        double mass = Shift * length / (Denominator(left) * Denominator(right));
        double beta = (Shift - 1) * length / Denominator(left);
        // The logarithmic expression loses precision near the end of a clipped triangle.
        double mean = beta < 1e-3
            ? 0.5 + beta * (1.0 / 6 + beta * (1.0 / 12 + beta / 20))
            : (beta + (1 - beta) * Math.Log(1 - beta)) / (beta * beta);
        return mass * (1 + slope * (left - center + length * mean));
    }
}
