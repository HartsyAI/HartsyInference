namespace HartsyInference.Audio.Notation;

/// <summary>Chord timelines compared the way the format writes them.</summary>
internal static class AbcChordRuns
{
    /// <summary>Keeps the first event of each run of one symbol: repeating the active chord at a bar start is how the format writes it.</summary>
    internal static List<(long Time, string Symbol)> Of(IEnumerable<(long Time, string Symbol)> events)
    {
        List<(long Time, string Symbol)> result = [];
        foreach ((long time, string symbol) in events)
        {
            if (result.Count == 0 || result[^1].Symbol != symbol) result.Add((time, symbol));
        }
        return result;
    }

    internal static List<(long Time, string Symbol)> Of(IEnumerable<ScoreChord> chords) => Of(chords.Select(c => (c.Time, c.Symbol)));
}
