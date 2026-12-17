using HartsyInference.Audio.Dsp.Alignment;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>A word with its start and end in seconds from the start of the audio. <paramref name="Separator"/> is what stands before it in the transcript when it
/// follows another word (a space, or nothing in Chinese and Japanese or where two scripts that are written without spaces meet): the model decides it once, where it
/// knows the language and the text of each chunk, and the caller does not guess it again.</summary>
public sealed record CohereAsrWord(string Text, double Start, double End, string Separator = " ");

/// <summary>A word the audio could not hold, by its position among the words that carry CTC labels.</summary>
public sealed record CohereAsrUnalignedWord(string Text, int Index);

/// <summary>The words of one text timed on one stretch of audio, those that could not be timed, and what went wrong (null if nothing did).</summary>
public sealed record CohereAsrAlignment(IReadOnlyList<CohereAsrWord> Words, IReadOnlyList<CohereAsrUnalignedWord> Unaligned, string? Error);

/// <summary>Turns a text and the two alignment heads' outputs into word times: a CTC forced alignment of the text's labels on the word timestamp head's
/// frames (each encoder frame covers 8 spectrogram frames of 10 ms; for fast speech each is split in two), then, if the word boundary head's scores are
/// given, a dynamic program that moves each word's start and end to where that head scores them highest, within a window of the CTC time and with a
/// penalty per frame moved and a minimum word length.</summary>
public static class CohereAsrWordAligner
{
    private const double HopSeconds = 0.01;

    /// <summary>Times <paramref name="words"/> on one chunk of audio.</summary>
    /// <param name="words">Each word with its CTC labels (<see cref="CohereAsrAlignmentTokenizer.Words"/>).</param>
    /// <param name="ctcLogProbabilities">Row-major <c>[encoderFrames, classes]</c> log-probabilities of the word timestamp head.</param>
    /// <param name="encoderFrames">Rows of <paramref name="ctcLogProbabilities"/>.</param>
    /// <param name="classes">Columns of <paramref name="ctcLogProbabilities"/>.</param>
    /// <param name="blank">The CTC blank class.</param>
    /// <param name="spectrogramFrames">Valid spectrogram frames of the chunk.</param>
    /// <param name="boundaryScores">Raw word-start and word-end scores per spectrogram frame, row-major <c>[spectrogramFrames, 2]</c>, or null to keep the CTC times.</param>
    /// <param name="config">The boundary constants.</param>
    /// <param name="separator">What stood between two words in the text (a space, or nothing for Chinese and Japanese): a word with no labels (a lone
    /// <c>?</c> or <c>、</c>) joins the word before it with this between them, or the word after it if it comes first, so no text is lost.</param>
    public static CohereAsrAlignment Align(IReadOnlyList<(string Word, int[] Labels)> words, float[] ctcLogProbabilities, int encoderFrames, int classes, int blank,
        int spectrogramFrames, float[]? boundaryScores, CohereAsrConfig config, string separator = " ")
    {
        words = AttachUnlabelled(words, separator);
        int[] labels = [.. words.SelectMany(static w => w.Labels)];
        if (labels.Length == 0)
        {
            return new CohereAsrAlignment([], [], null);
        }
        int repeats = 0;
        for (int i = 1; i < labels.Length; i++)
        {
            repeats += labels[i] == labels[i - 1] ? 1 : 0;
        }

        // A frame per label and one between repeated labels; for faster speech each frame is split in two.
        int split = encoderFrames >= labels.Length + repeats ? 1 : encoderFrames * 2 >= labels.Length + repeats ? 2 : 0;
        if (split == 0)
        {
            return new CohereAsrAlignment([], Unaligned(words),
                $"{encoderFrames} frames are too few for {labels.Length} CTC labels with {repeats} adjacent repeats, even with each frame split in two.");
        }

        int frames = encoderFrames * split;
        float[] logProbabilities = ctcLogProbabilities;
        if (split > 1)
        {
            logProbabilities = new float[frames * classes];
            for (int frame = 0; frame < frames; frame++)
            {
                Array.Copy(ctcLogProbabilities, (frame / split) * classes, logProbabilities, frame * classes, classes);
            }
        }

        (int[] frameLabels, float[] frameScores) = CtcForcedAligner.Align(logProbabilities, frames, classes, labels, blank);
        IReadOnlyList<CtcSpan> spans = CtcForcedAligner.MergeTokens(frameLabels, frameScores, blank);
        int step = config.SubsamplingFactor / split;
        if (spans.Count != labels.Length)
        {
            return new CohereAsrAlignment([], Unaligned(words), $"The alignment found {spans.Count} label spans for {labels.Length} labels.");
        }

        // Each word runs from its first label's start to its last label's end, on spectrogram frames; the head's last frame can pass the end of the audio.
        List<(string Word, int Start, int End)> spanned =
            [.. CtcWordSpans.Group(spans, [.. words.Select(static w => w.Labels.Length)]).Select(w => (words[w.Word].Word, w.Start * step, w.End * step))];

        List<CohereAsrWord> ctcTimed = [.. spanned.Select(w => new CohereAsrWord(w.Word, w.Start * HopSeconds, Math.Max(w.Start, Math.Min(w.End, spectrogramFrames)) * HopSeconds))];
        if (boundaryScores is null)
        {
            return new CohereAsrAlignment(ctcTimed, [], null);
        }

        // Log-sigmoid scores of a word starting and ending at each spectrogram frame, plus a repeated last position where the last word can end.
        double[] starts = new double[spectrogramFrames + 1];
        double[] ends = new double[spectrogramFrames + 1];
        for (int t = 0; t < spectrogramFrames; t++)
        {
            starts[t] = LogSigmoid(boundaryScores[t * 2]);
            ends[t] = LogSigmoid(boundaryScores[t * 2 + 1]);
        }
        starts[spectrogramFrames] = starts[spectrogramFrames - 1];
        ends[spectrogramFrames] = ends[spectrogramFrames - 1];

        (int Start, int End)[]? placed = WordBoundaryPlacer.Place(starts, ends, [.. spanned.Select(static w => ((double)w.Start, (double)w.End))],
            config.BoundaryWindowFrames, config.BoundaryPenalty, config.BoundaryMinDurationFrames);
        if (placed is null)
        {
            // No placement keeps every word long enough within its window (very fast speech): the words keep the CTC times.
            return new CohereAsrAlignment(ctcTimed, [],
                $"Infeasible word boundary placement: {spanned.Count} words in {spectrogramFrames} spectrogram frames with a minimum of "
                + $"{config.BoundaryMinDurationFrames} frames and a window of {config.BoundaryWindowFrames}; the words keep the word timestamp head's times.");
        }
        List<CohereAsrWord> timed = [];
        for (int i = 0; i < spanned.Count; i++)
        {
            timed.Add(new CohereAsrWord(spanned[i].Word, placed[i].Start * HopSeconds, placed[i].End * HopSeconds));
        }
        return new CohereAsrAlignment(timed, [], null);
    }

    /// <summary>The words that carry labels, each with the unlabelled words around it (punctuation on its own) joined to it.</summary>
    internal static IReadOnlyList<(string Word, int[] Labels)> AttachUnlabelled(IReadOnlyList<(string Word, int[] Labels)> words, string separator)
    {
        if (words.All(static w => w.Labels.Length > 0) || words.All(static w => w.Labels.Length == 0))
        {
            return words;
        }
        List<(string Word, int[] Labels)> result = [];
        string leading = string.Empty;
        foreach ((string word, int[] labels) in words)
        {
            if (labels.Length > 0)
            {
                result.Add((leading.Length == 0 ? word : leading + separator + word, labels));
                leading = string.Empty;
            }
            else if (result.Count > 0)
            {
                (string previous, int[] previousLabels) = result[^1];
                result[^1] = (previous + separator + word, previousLabels);
            }
            else
            {
                leading = leading.Length == 0 ? word : leading + separator + word;
            }
        }
        return result;
    }

    private static List<CohereAsrUnalignedWord> Unaligned(IReadOnlyList<(string Word, int[] Labels)> words)
    {
        List<CohereAsrUnalignedWord> result = [];
        int index = 0;
        foreach ((string word, int[] labels) in words)
        {
            if (labels.Length > 0)
            {
                result.Add(new CohereAsrUnalignedWord(word, index++));
            }
        }
        return result;
    }

    /// <summary>The numerically stable <c>log(1 / (1 + e^-x))</c>, rounded to float32 as the reference computes it.</summary>
    private static double LogSigmoid(float x) => (float)(x >= 0 ? -Math.Log(1.0 + Math.Exp(-(double)x)) : x - Math.Log(1.0 + Math.Exp(x)));
}
