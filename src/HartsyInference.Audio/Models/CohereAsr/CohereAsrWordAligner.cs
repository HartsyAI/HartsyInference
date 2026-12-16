using HartsyInference.Audio.Dsp.Alignment;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>A word with its start and end in seconds from the start of the audio.</summary>
public sealed record CohereAsrWord(string Text, double Start, double End);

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
    private const double Unreachable = -1e18;

    /// <summary>Times <paramref name="words"/> on one chunk of audio.</summary>
    /// <param name="words">Each word with its CTC labels (<see cref="CohereAsrAlignmentTokenizer.Words"/>).</param>
    /// <param name="ctcLogProbabilities">Row-major <c>[encoderFrames, classes]</c> log-probabilities of the word timestamp head.</param>
    /// <param name="encoderFrames">Rows of <paramref name="ctcLogProbabilities"/>.</param>
    /// <param name="classes">Columns of <paramref name="ctcLogProbabilities"/>.</param>
    /// <param name="blank">The CTC blank class.</param>
    /// <param name="spectrogramFrames">Valid spectrogram frames of the chunk.</param>
    /// <param name="boundaryScores">Raw word-start and word-end scores per spectrogram frame, row-major <c>[spectrogramFrames, 2]</c>, or null to keep the CTC times.</param>
    /// <param name="config">The boundary constants.</param>
    public static CohereAsrAlignment Align(IReadOnlyList<(string Word, int[] Labels)> words, float[] ctcLogProbabilities, int encoderFrames, int classes, int blank,
        int spectrogramFrames, float[]? boundaryScores, CohereAsrConfig config)
    {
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
        List<(string Word, int Start, int End)> spanned = [];
        int next = 0;
        foreach ((string word, int[] wordLabels) in words)
        {
            if (wordLabels.Length == 0)
            {
                continue;
            }
            int start = spans[next].Start * step;
            int end = spans[next + wordLabels.Length - 1].End * step;
            next += wordLabels.Length;
            spanned.Add((word, start, end));
        }

        List<CohereAsrWord> ctcTimed = [.. spanned.Select(w => new CohereAsrWord(w.Word, w.Start * HopSeconds, Math.Min(w.End, spectrogramFrames) * HopSeconds))];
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

        (int Start, int End)[]? placed = PlaceBoundaries(starts, ends, [.. spanned.Select(static w => ((double)w.Start, (double)w.End))],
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

    /// <summary>Places the start and end of every word, <c>start1 &lt; end1 &lt;= start2 &lt; end2 &lt;= ...</c>, each word at least <paramref name="minDuration"/>
    /// frames long and each boundary within <paramref name="window"/> frames of its anchor, to maximize the boundary scores less <paramref name="penalty"/> per frame
    /// from the anchors. Null when no placement satisfies the constraints.</summary>
    internal static (int Start, int End)[]? PlaceBoundaries(double[] startScores, double[] endScores, (double Start, double End)[] anchors, int window, double penalty,
        int minDuration)
    {
        if (anchors.Length == 0)
        {
            return [];
        }
        int positionsCount = startScores.Length;
        int boundaries = 2 * anchors.Length;
        (int Start, int[] Index)[] back = new (int, int[])[boundaries];
        int previousStart = 0;
        double[] previousValues = [];
        double[] previousBest = [];
        int[] previousBestIndex = [];

        for (int boundary = 0; boundary < boundaries; boundary++)
        {
            double anchor = boundary % 2 == 0 ? anchors[boundary / 2].Start : anchors[boundary / 2].End;
            int low = (int)Math.Max(0, Math.Floor(anchor - window));
            int high = (int)Math.Min(positionsCount - 1, Math.Ceiling(anchor + window));
            if (low > high)
            {
                return null;
            }
            int length = high - low + 1;
            double[] source = boundary % 2 == 0 ? startScores : endScores;
            double[] scores = new double[length];
            for (int i = 0; i < length; i++)
            {
                scores[i] = source[low + i] - penalty * Math.Abs(low + i - anchor);
            }

            double[] values;
            if (boundary == 0)
            {
                values = scores;
            }
            else
            {
                // An end comes at least minDuration frames after its start, a start no earlier than the previous end.
                int gap = boundary % 2 == 1 ? minDuration : 0;
                values = new double[length];
                int[] pointer = new int[length];
                for (int i = 0; i < length; i++)
                {
                    int latest = Math.Min(low + i - gap, previousStart + previousValues.Length - 1) - previousStart;
                    bool reachable = latest >= 0;
                    double best = reachable ? previousBest[latest] : Unreachable;
                    values[i] = best > Unreachable / 2 ? scores[i] + best : Unreachable;
                    pointer[i] = reachable ? previousBestIndex[latest] : 0;
                }
                back[boundary] = (previousStart, pointer);
            }
            double maximum = double.NegativeInfinity;
            foreach (double v in values)
            {
                maximum = Math.Max(maximum, v);
            }
            if (maximum < Unreachable / 2)
            {
                return null;
            }

            previousStart = low;
            previousValues = values;
            previousBest = new double[length];
            previousBestIndex = new int[length];
            double running = double.NegativeInfinity;
            int runningIndex = 0;
            for (int i = 0; i < length; i++)
            {
                running = Math.Max(running, values[i]);
                // Among equal running maxima, the latest position.
                if (values[i] >= running)
                {
                    runningIndex = i;
                }
                previousBest[i] = running;
                previousBestIndex[i] = runningIndex;
            }
        }

        int argMax = 0;
        for (int i = 1; i < previousValues.Length; i++)
        {
            if (previousValues[i] > previousValues[argMax])
            {
                argMax = i;
            }
        }
        int position = previousStart + argMax;
        int[] path = new int[boundaries];
        path[boundaries - 1] = position;
        int windowStart = previousStart;
        for (int boundary = boundaries - 1; boundary > 0; boundary--)
        {
            (int start, int[] index) = back[boundary];
            position = start + index[position - windowStart];
            windowStart = start;
            path[boundary - 1] = position;
        }
        (int, int)[] result = new (int, int)[anchors.Length];
        for (int word = 0; word < anchors.Length; word++)
        {
            result[word] = (path[2 * word], path[2 * word + 1]);
        }
        return result;
    }
}
