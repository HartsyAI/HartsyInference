namespace HartsyInference.Audio.Notation;

/// <summary>The key signatures the dialect names, and what each does to the seven note letters.</summary>
public static class AbcKeySignatures
{
    /// <summary>Note letters in scale order, which is also the index order of an accidental vector.</summary>
    public const string Letters = "CDEFGAB";

    /// <summary>Pitch class of each letter in <see cref="Letters"/>.</summary>
    public static readonly IReadOnlyList<int> NaturalPitchClasses = [0, 2, 4, 5, 7, 9, 11];

    /// <summary>Signed accidental count of every key signature ABC can name: positive is sharps, negative flats.</summary>
    private static readonly Dictionary<string, int> _accidentalCounts = new(StringComparer.Ordinal)
    {
        ["C"] = 0, ["G"] = 1, ["D"] = 2, ["A"] = 3, ["E"] = 4, ["B"] = 5, ["F#"] = 6, ["C#"] = 7,
        ["F"] = -1, ["Bb"] = -2, ["Eb"] = -3, ["Ab"] = -4, ["Db"] = -5, ["Gb"] = -6, ["Cb"] = -7,
        ["Am"] = 0, ["Em"] = 1, ["Bm"] = 2, ["F#m"] = 3, ["C#m"] = 4, ["G#m"] = 5, ["D#m"] = 6, ["A#m"] = 7,
        ["Dm"] = -1, ["Gm"] = -2, ["Cm"] = -3, ["Fm"] = -4, ["Bbm"] = -5, ["Ebm"] = -6, ["Abm"] = -7,
    };

    /// <summary>Whether <paramref name="key"/> is a major or minor key signature the dialect names.</summary>
    public static bool IsKey(string key) => _accidentalCounts.ContainsKey(key);

    /// <summary>Accidental per note letter (-1 flat, 0 natural, 1 sharp), indexed as <see cref="Letters"/>.</summary>
    public static bool TryGetAccidentals(string key, out int[] accidentals)
    {
        accidentals = new int[Letters.Length];
        if (!_accidentalCounts.TryGetValue(key, out int count)) return false;
        string order = count > 0 ? "FCGDAEB" : "BEADGCF";
        for (int i = 0; i < Math.Abs(count); i++)
        {
            accidentals[Letters.IndexOf(order[i])] = count > 0 ? 1 : -1;
        }
        return true;
    }
}
