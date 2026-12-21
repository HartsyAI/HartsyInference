namespace HartsyInference.Audio.Notation;

/// <summary>The section labels the format usually carries in a <c>% label</c> comment.</summary>
public static class AbcSectionLabels
{
    /// <summary>The usual labels.</summary>
    public static readonly IReadOnlyList<string> Known =
        ["intro", "verse", "pre-chorus", "chorus", "bridge", "interlude", "outro", "instrumental"];

    /// <summary>The usual labels as a comma-separated list.</summary>
    internal static string Text => string.Join(", ", Known);

    /// <summary>Whether a label is one of the usual ones; the comparison is exact.</summary>
    public static bool IsKnown(string label)
    {
        foreach (string known in Known)
        {
            if (string.Equals(known, label, StringComparison.Ordinal)) return true;
        }
        return false;
    }
}
