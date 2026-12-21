using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Notation;

/// <summary>The quoted chord vocabulary of the dialect.</summary>
public static partial class AbcChordSymbols
{
    /// <summary>The quality suffixes a chord symbol may carry after its root.</summary>
    public static readonly IReadOnlyList<string> Qualities =
        ["", "m", "dim", "aug", "7", "maj7", "m7", "dim7", "m7b5", "sus4", "sus2", "6", "m6", "7sus4", "m(maj7)"];

    // \A and \z rather than ^ and $: Python's fullmatch does not tolerate a trailing newline.
    [GeneratedRegex(@"\A[A-G](?:bb|##|b|#)?(?:|m|dim|aug|7|maj7|m7|dim7|m7b5|sus4|sus2|6|m6|7sus4|m\(maj7\))(?:/[A-G](?:bb|##|b|#)?)?\z")]
    private static partial Regex ChordRegex();

    /// <summary>Whether the whole text is a root, a quality from <see cref="Qualities"/> and an optional slash bass.</summary>
    public static bool IsChord(string text) => ChordRegex().IsMatch(text);
}
