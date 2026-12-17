namespace HartsyInference.Audio.Dsp.Alignment;

/// <summary>Groups the label spans of a CTC alignment into words: a word with <c>n</c> labels runs from the start of its first label's span to the end of its
/// last, and a word with no label (punctuation only) has no span.</summary>
public static class CtcWordSpans
{
    /// <summary>The frame range of each word that has labels, in order.</summary>
    /// <param name="spans">One span per label, in label order (<see cref="CtcForcedAligner.MergeTokens"/>).</param>
    /// <param name="labelCounts">The number of labels of each word, zero for a word without any.</param>
    /// <returns>For each word with labels, its index in <paramref name="labelCounts"/> and its frames <c>[Start, End)</c>.</returns>
    /// <exception cref="ArgumentException">The counts do not add up to the number of spans.</exception>
    public static IReadOnlyList<(int Word, int Start, int End)> Group(IReadOnlyList<CtcSpan> spans, IReadOnlyList<int> labelCounts)
    {
        ArgumentNullException.ThrowIfNull(spans);
        ArgumentNullException.ThrowIfNull(labelCounts);
        int total = 0;
        foreach (int count in labelCounts)
        {
            total += count;
        }
        if (total != spans.Count)
        {
            throw new ArgumentException($"The words hold {total} labels and the alignment has {spans.Count} spans.", nameof(labelCounts));
        }
        List<(int, int, int)> result = [];
        int next = 0;
        for (int word = 0; word < labelCounts.Count; word++)
        {
            int count = labelCounts[word];
            if (count == 0)
            {
                continue;
            }
            result.Add((word, spans[next].Start, spans[next + count - 1].End));
            next += count;
        }
        return result;
    }
}
