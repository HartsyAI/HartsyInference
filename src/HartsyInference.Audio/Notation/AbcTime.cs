namespace HartsyInference.Audio.Notation;

/// <summary>The exact time grid of the two-voice ABC dialect, counted in whole ticks.
///
/// <para>A tick is 1/256 of a quarter note. Every <c>L:</c> and meter denominator is a power of two up to 1024, so a unit
/// length is a whole multiple of 1/1024 of a whole note (one tick), a meter beat likewise, and a note or a bar is a whole
/// number of units or beats. Every time in the dialect is a sum of such lengths, so a <see cref="long"/> tick count is
/// exact; the reader refuses a numerator, tempo or total length that would leave <see cref="long"/> instead.</para></summary>
public static class AbcTime
{
    /// <summary>Ticks in one quarter note.</summary>
    public const int TicksPerQuarter = 256;

    /// <summary>The largest <c>L:</c> and meter denominator the dialect allows.</summary>
    public const int MaxUnitDenominator = 1024;

    /// <summary>Ticks in one whole note, which is what a denominator of 1 spans.</summary>
    public const int TicksPerWholeNote = 1024;

    /// <summary>The longest score the reader accepts, far past any real one; it keeps every sum inside <see cref="long"/>.</summary>
    public const long MaxTicks = 1L << 60;

    /// <summary>Nominal playing time of a tick count at a quarter-note tempo.</summary>
    public static double Seconds(long ticks, long bpm) => ticks * 60.0 / (TicksPerQuarter * (double)bpm);

    /// <summary>A tick count as quarter notes in lowest terms, written as a whole number or <c>n/d</c>.</summary>
    public static string Quarters(long ticks)
    {
        long gcd = Gcd(Math.Abs(ticks), TicksPerQuarter);
        long numerator = ticks / gcd;
        long denominator = TicksPerQuarter / gcd;
        return denominator == 1 ? numerator.ToString(System.Globalization.CultureInfo.InvariantCulture)
            : numerator.ToString(System.Globalization.CultureInfo.InvariantCulture) + "/"
              + denominator.ToString(System.Globalization.CultureInfo.InvariantCulture);
    }

    /// <summary>Whether a value is a power of two between 1 and <see cref="MaxUnitDenominator"/>.</summary>
    internal static bool IsDenominator(long value) => value >= 1 && value <= MaxUnitDenominator && (value & (value - 1)) == 0;

    internal static long Gcd(long left, long right)
    {
        while (right != 0)
        {
            (left, right) = (right, left % right);
        }
        return left == 0 ? 1 : left;
    }
}
