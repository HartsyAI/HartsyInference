namespace HartsyInference.Audio.Models.Music;

/// <summary>Reads a phase's logit window out of a full-vocabulary projection.</summary>
internal static class Yue2HeadWindow
{
    /// <summary>Copies the <see cref="Yue2Protocol.Window"/> of <paramref name="phase"/> from <paramref name="fullLogits"/>
    /// into <paramref name="destination"/>.</summary>
    /// <exception cref="InvalidOperationException"><paramref name="fullLogits"/> ends before the window does.</exception>
    internal static void Copy(ReadOnlySpan<float> fullLogits, Yue2Phase phase, Span<float> destination)
    {
        (int start, int count) = Yue2Protocol.Window(phase);
        if (fullLogits.Length < start + count)
        {
            throw new InvalidOperationException(
                $"The output head holds {fullLogits.Length} logits, too few for the {phase} window [{start}, {start + count}).");
        }
        fullLogits.Slice(start, count).CopyTo(destination);
    }
}
