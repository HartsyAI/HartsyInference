namespace HartsyInference.Core.Numerics;

/// <summary>Numerically stable <c>log(sum(exp(x)))</c>, summed in double.</summary>
public static class LogSumExp
{
    /// <summary>For each column <c>c</c> of <paramref name="values"/> (<c>[rows, cols]</c>, row-major): <c>log(sum over rows of
    /// exp(values[r, c] / divisor))</c>.</summary>
    /// <param name="divisor">What every value is divided by first (a temperature or <c>sqrt(width)</c>); must be positive and finite.</param>
    /// <param name="destination">One value per column.</param>
    /// <exception cref="ArgumentException">The lengths do not match the shape, or a value is not finite.</exception>
    public static void OverRows(ReadOnlySpan<float> values, int rows, int cols, float divisor, Span<float> destination)
    {
        if (rows < 1 || cols < 1 || values.Length != (long)rows * cols || destination.Length != cols)
        {
            throw new ArgumentException("Values must be [rows, cols] and the destination one value per column.");
        }
        if (!(divisor > 0f) || !float.IsFinite(divisor))
        {
            throw new ArgumentOutOfRangeException(nameof(divisor), divisor, "The divisor must be positive and finite.");
        }
        for (int c = 0; c < cols; c++)
        {
            double top = double.NegativeInfinity;
            for (int r = 0; r < rows; r++)
            {
                float value = values[(r * cols) + c];
                if (!float.IsFinite(value))
                {
                    throw new ArgumentException($"Value [{r}, {c}] is not finite.", nameof(values));
                }
                top = Math.Max(top, value / divisor);
            }
            double sum = 0;
            for (int r = 0; r < rows; r++)
            {
                sum += Math.Exp((values[(r * cols) + c] / divisor) - top);
            }
            destination[c] = (float)(top + Math.Log(sum));
        }
    }

    /// <summary>Turns <paramref name="row"/> of logits into log-probabilities in place: each value less the log of the sum of exponentials of the row (the
    /// exponentials in float, summed in double, as torch's <c>log_softmax</c> does in float32). An empty row is left alone.</summary>
    public static void LogSoftmaxInPlace(Span<float> row)
    {
        if (row.IsEmpty)
        {
            return;
        }
        float max = float.NegativeInfinity;
        foreach (float v in row)
        {
            max = MathF.Max(max, v);
        }
        double sum = 0;
        foreach (float v in row)
        {
            sum += MathF.Exp(v - max);
        }
        float lse = max + (float)Math.Log(sum);
        for (int i = 0; i < row.Length; i++)
        {
            row[i] -= lse;
        }
    }
}
