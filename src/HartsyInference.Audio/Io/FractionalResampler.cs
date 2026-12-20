using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Io;

/// <summary>Reads a signal at evenly spaced places whose distance need not be a ratio of small whole numbers, through a Kaiser-windowed
/// sinc.</summary>
/// <remarks>The rate resamplers build one filter for every phase of a whole-number ratio, which gets too large when the two rates have no common
/// divisor. Here the filter comes from one table, interpolated between its phases. There is no filter against aliasing: for a step above 1 the
/// signal must hold nothing above half of the new rate.</remarks>
public static class FractionalResampler
{
    private const int HalfWidth = 32, Phases = 1024;
    private const double KaiserBeta = 8;

    private static readonly float[] Table = Design();

    /// <summary>The values at 0, <paramref name="step"/>, 2 × <paramref name="step"/> and so on, in samples of the input.</summary>
    public static float[] Read(ReadOnlyMemory<float> input, double step, int count)
    {
        if (!(step > 0)) throw new ArgumentOutOfRangeException(nameof(step), step, "The step must be above 0.");
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        float[] output = new float[count];
        CpuParallel.ForRanges(count, 1 << 15, 4 * HalfWidth, (start, length) =>
        {
            ReadOnlySpan<float> source = input.Span;
            for (long i = start; i < start + length; i++)
            {
                double at = i * step;
                long before = (long)Math.Floor(at);
                double phase = (at - before) * Phases;
                int row = Math.Min((int)phase, Phases - 1);
                float mix = (float)(phase - row);
                ReadOnlySpan<float> low = Table.AsSpan(row * 2 * HalfWidth, 2 * HalfWidth);
                ReadOnlySpan<float> high = Table.AsSpan((row + 1) * 2 * HalfWidth, 2 * HalfWidth);
                long first = before - HalfWidth + 1;
                int from = (int)Math.Max(0, -first), to = (int)Math.Min(2 * HalfWidth, source.Length - first);
                float sum = 0;
                for (int k = from; k < to; k++) sum += source[(int)(first + k)] * (low[k] + mix * (high[k] - low[k]));
                output[i] = sum;
            }
        });
        return output;
    }

    /// <summary>One row for every phase and one for the next whole sample, which the last phase interpolates towards.</summary>
    private static float[] Design()
    {
        float[] table = new float[(Phases + 1) * 2 * HalfWidth];
        double norm = 1 / Resampler.BesselI0(KaiserBeta);
        for (int row = 0; row <= Phases; row++)
        {
            for (int k = 0; k < 2 * HalfWidth; k++)
            {
                double t = k - HalfWidth + 1 - row / (double)Phases, r = t / HalfWidth;
                double window = Math.Abs(r) < 1 ? Resampler.BesselI0(KaiserBeta * Math.Sqrt(1 - r * r)) * norm : 0;
                table[row * 2 * HalfWidth + k] = (float)((t == 0 ? 1 : Math.Sin(Math.PI * t) / (Math.PI * t)) * window);
            }
        }
        return table;
    }
}
