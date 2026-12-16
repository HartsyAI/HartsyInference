namespace HartsyInference.Audio.Dsp.Alignment;

/// <summary>Forced alignment of a label sequence onto per-frame CTC log-probabilities: the highest-scoring path through the usual
/// blank-interleaved lattice (Viterbi), in float32 as torchaudio's CPU kernel computes it (<c>torchaudio.functional.forced_align</c>,
/// torchaudio 2.x, BSD-2-Clause; this is a re-implementation of that recursion, not a copy of its source).
///
/// <para><b>Ties</b> resolve as in that kernel: a state keeps its own previous score (the "stay" move) unless the "skip" move (two states back, allowed
/// only into a label that differs from the one before it) is strictly better than both others, or the "advance" move (one state back) is strictly
/// better than both others; when skip and advance tie above stay, stay is taken. At the end the last label's state wins only if it is strictly
/// better than the closing blank's, so the path ends in the closing blank on a tie. Frames where several paths score the same (a lattice with free
/// frames, as chunked audio makes) therefore align the same way torchaudio does.</para></summary>
public static class CtcForcedAligner
{
    private const float NegativeInfinity = float.NegativeInfinity;

    /// <summary>Frames a target sequence needs: one per label, plus one blank between each pair of equal neighbours.</summary>
    public static int RequiredFrames(ReadOnlySpan<int> targets)
    {
        int needed = targets.Length;
        for (int i = 1; i < targets.Length; i++)
        {
            if (targets[i] == targets[i - 1])
            {
                needed++;
            }
        }
        return needed;
    }

    /// <summary>Aligns <paramref name="targets"/> to <paramref name="logProbs"/>, a row-major <c>[frames, classes]</c> matrix.</summary>
    /// <returns>The label of every frame (the blank where none is emitted) and the log-probability the path takes at each frame.</returns>
    /// <exception cref="ArgumentException">The targets need more frames than the input has, a label is outside the classes, or a score is not finite.</exception>
    public static (int[] Labels, float[] Scores) Align(ReadOnlySpan<float> logProbs, int frames, int classes, ReadOnlySpan<int> targets, int blank)
    {
        if (frames <= 0 || classes <= 0 || logProbs.Length != (long)frames * classes)
        {
            throw new ArgumentException($"{logProbs.Length} log-probabilities are not {frames} frames of {classes} classes.", nameof(logProbs));
        }
        foreach (float value in logProbs)
        {
            if (!float.IsFinite(value))
            {
                throw new ArgumentException("The log-probabilities must all be finite.", nameof(logProbs));
            }
        }
        if (blank < 0 || blank >= classes)
        {
            throw new ArgumentOutOfRangeException(nameof(blank));
        }
        if (targets.Length == 0)
        {
            throw new ArgumentException("There is nothing to align.", nameof(targets));
        }
        foreach (int target in targets)
        {
            if (target < 0 || target >= classes || target == blank)
            {
                throw new ArgumentException($"Label {target} is the blank or outside the {classes} classes.", nameof(targets));
            }
        }
        int needed = RequiredFrames(targets);
        if (frames < needed)
        {
            throw new ArgumentException(
                $"{frames} frames are too few for {targets.Length} labels ({needed} needed with the blanks between repeats).", nameof(frames));
        }

        long cells = (long)frames * (2L * targets.Length + 1);
        if (cells > int.MaxValue)
        {
            throw new ArgumentException($"{frames} frames of {2L * targets.Length + 1} states ({cells} cells) are too many to align at once.", nameof(frames));
        }
        int states = 2 * targets.Length + 1;
        int[] stateLabels = new int[states];
        for (int s = 0; s < states; s++)
        {
            stateLabels[s] = (s & 1) == 0 ? blank : targets[s / 2];
        }
        float[] previous = new float[states];
        float[] current = new float[states];
        byte[] steps = new byte[frames * states];
        Array.Fill(previous, NegativeInfinity);
        previous[0] = logProbs[blank];
        previous[1] = logProbs[stateLabels[1]];
        for (int t = 1; t < frames; t++)
        {
            ReadOnlySpan<float> row = logProbs.Slice(t * classes, classes);
            for (int s = 0; s < states; s++)
            {
                float stay = previous[s];
                float advance = s > 0 ? previous[s - 1] : NegativeInfinity;
                float skip = s > 1 && stateLabels[s] != blank && stateLabels[s] != stateLabels[s - 2] ? previous[s - 2] : NegativeInfinity;
                byte step = 0;
                float best = stay;
                if (skip > advance && skip > stay)
                {
                    best = skip;
                    step = 2;
                }
                else if (advance > stay && advance > skip)
                {
                    best = advance;
                    step = 1;
                }
                steps[t * states + s] = step;
                current[s] = best + row[stateLabels[s]];
            }
            (previous, current) = (current, previous);
        }

        int state = states - 1;
        if (states > 1 && previous[states - 2] >= previous[states - 1])
        {
            state = states - 2;
        }
        int[] labels = new int[frames];
        float[] scores = new float[frames];
        for (int t = frames - 1; t >= 0; t--)
        {
            labels[t] = stateLabels[state];
            scores[t] = logProbs[t * classes + labels[t]];
            state -= steps[t * states + state];
        }
        return (labels, scores);
    }

    /// <summary>Merges runs of one non-blank label into spans, as torchaudio's <c>merge_tokens</c> does (end exclusive, score the mean of the frames' scores);
    /// a blank between two equal labels keeps them apart.</summary>
    public static IReadOnlyList<CtcSpan> MergeTokens(ReadOnlySpan<int> labels, ReadOnlySpan<float> scores, int blank)
    {
        if (labels.Length != scores.Length)
        {
            throw new ArgumentException("Labels and scores must have one entry per frame.", nameof(scores));
        }
        List<CtcSpan> spans = [];
        int start = 0;
        for (int t = 1; t <= labels.Length; t++)
        {
            if (t < labels.Length && labels[t] == labels[start])
            {
                continue;
            }
            if (labels[start] != blank)
            {
                float sum = 0f;
                for (int i = start; i < t; i++)
                {
                    sum += scores[i];
                }
                spans.Add(new CtcSpan(labels[start], start, t, sum / (t - start)));
            }
            start = t;
        }
        return spans;
    }
}
