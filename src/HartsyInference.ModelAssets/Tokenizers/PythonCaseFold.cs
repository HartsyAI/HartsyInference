using System.Globalization;
using System.Text;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Python's <c>str.casefold()</c> (full Unicode case folding), for ports of tokenizers and processors that fold text before encoding it. It is not
/// <see cref="string.ToLowerInvariant"/>: <c>ß</c> folds to <c>ss</c>, a final sigma to <c>σ</c>, <c>ΐ</c> and <c>ΰ</c> to three code points, <c>İ</c> to <c>i̇</c>, and the
/// Cherokee letters to upper case. The table (<c>PythonCaseFold.Table.cs</c>) is generated from Python 3.12's own data.</summary>
public static partial class PythonCaseFold
{
    private static readonly Lazy<Dictionary<int, string>> Table = new(Parse);

    /// <summary>The case-folded form of <paramref name="text"/>.</summary>
    public static string Apply(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        StringBuilder result = new(text.Length);
        Dictionary<int, string> table = Table.Value;
        foreach (Rune rune in text.EnumerateRunes())
        {
            result.Append(table.TryGetValue(rune.Value, out string? folded) ? folded : rune.ToString());
        }
        return result.ToString();
    }

    private static Dictionary<int, string> Parse()
    {
        Dictionary<int, string> table = new(1600);
        foreach (string row in Rows)
        {
            foreach (string entry in row.Split(';', StringSplitOptions.RemoveEmptyEntries))
            {
                int equals = entry.IndexOf('=');
                int cp = int.Parse(entry.AsSpan(0, equals), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                StringBuilder folded = new();
                foreach (string part in entry[(equals + 1)..].Split('+'))
                {
                    folded.Append(char.ConvertFromUtf32(int.Parse(part, NumberStyles.HexNumber, CultureInfo.InvariantCulture)));
                }
                table[cp] = folded.ToString();
            }
        }
        return table;
    }
}
