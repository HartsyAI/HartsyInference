using System.Globalization;

namespace HartsyInference.Core.Numerics;

/// <summary>Fixed-point text of a double as Python's <c>"{:.Nf}"</c> writes it: the exact binary value is rounded to the digit, a tie to the even
/// one. <c>double.ToString("F2")</c> differs on ties that the binary value makes exact (0.125 gives 0.13 there and 0.12 in Python).</summary>
public static class FixedDecimal
{
    private const int MaxDecimals = 9;
    private const double MaxMagnitude = 1e9;

    /// <summary><paramref name="value"/> with <paramref name="decimals"/> digits after the point (none, and no point, for 0). A negative
    /// value keeps its sign,
    /// also when it rounds to zero, as Python does.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="value"/> is not finite or beyond 1e9, or <paramref name="decimals"/>
    /// is outside 0 to 9.</exception>
    public static string Format(double value, int decimals)
    {
        if (decimals < 0 || decimals > MaxDecimals)
        {
            throw new ArgumentOutOfRangeException(nameof(decimals), decimals, $"Decimals run from 0 to {MaxDecimals}.");
        }
        if (!double.IsFinite(value) || Math.Abs(value) >= MaxMagnitude)
        {
            throw new ArgumentOutOfRangeException(nameof(value), value, "The value must be finite and below 1e9 in magnitude.");
        }
        string exact = Math.Abs(value).ToString("F40", CultureInfo.InvariantCulture);
        int dot = exact.IndexOf('.');
        long unit = 1;
        for (int i = 0; i < decimals; i++)
        {
            unit *= 10;
        }
        long scaled = long.Parse(exact.AsSpan(0, dot), CultureInfo.InvariantCulture) * unit;
        if (decimals > 0)
        {
            scaled += long.Parse(exact.AsSpan(dot + 1, decimals), CultureInfo.InvariantCulture);
        }
        ReadOnlySpan<char> rest = exact.AsSpan(dot + 1 + decimals);
        int first = rest[0] - '0';
        bool tie = first == 5 && rest.Slice(1).IndexOfAnyExcept('0') < 0;
        if (first > 5 || (first == 5 && !tie) || (tie && (scaled & 1) == 1))
        {
            scaled++;
        }
        string sign = double.IsNegative(value) ? "-" : string.Empty;
        string whole = (scaled / unit).ToString(CultureInfo.InvariantCulture);
        return decimals == 0 ? sign + whole : sign + whole + "." + (scaled % unit).ToString("D" + decimals, CultureInfo.InvariantCulture);
    }
}
