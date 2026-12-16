namespace HartsyInference.Audio.Dsp.Windowing;

/// <summary>Splits a long clip into chunks no longer than a limit, cutting each chunk inside the last stretch of its span at the start of the
/// quietest fixed-size window. This is the plain rule NeMo-lineage speech models use for audio past their window (Cohere Transcribe's feature
/// extractor): no silence thresholds, no minimum run, just the lowest RMS among non-overlapping windows. <see cref="SpeechWindowPlanner"/> is the
/// other planner here and answers a different question (it hunts for a real pause and merges short tails); a model whose reference splits this way
/// needs this one to match the reference chunk for chunk.</summary>
public static class EnergyChunkPlanner
{
    /// <summary>The chunks of <paramref name="audio"/> as <c>[start, end)</c> sample ranges, in order, covering it exactly.</summary>
    /// <param name="audio">Mono samples.</param>
    /// <param name="chunkSamples">Longest chunk.</param>
    /// <param name="boundaryContextSamples">Width of the stretch at the end of a full-length span in which the cut is searched.</param>
    /// <param name="energyWindowSamples">Width of each candidate window; a stretch no wider than this is cut at its middle.</param>
    public static IReadOnlyList<(int Start, int End)> Plan(ReadOnlySpan<float> audio, int chunkSamples, int boundaryContextSamples,
        int energyWindowSamples)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(chunkSamples, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(boundaryContextSamples, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(energyWindowSamples, 1);
        int total = audio.Length;
        if (total <= chunkSamples)
        {
            return total > 0 ? [(0, total)] : [];
        }

        List<(int, int)> chunks = [];
        int index = 0;
        while (index < total)
        {
            if ((long)index + chunkSamples >= total)
            {
                chunks.Add((index, total));
                break;
            }

            int searchStart = Math.Max(index, index + chunkSamples - boundaryContextSamples);
            int searchEnd = Math.Min(index + chunkSamples, total);
            int split = searchEnd <= searchStart
                ? index + chunkSamples
                : QuietestWindowStart(audio, searchStart, searchEnd, energyWindowSamples);
            split = Math.Max(index + 1, Math.Min(split, total));
            chunks.Add((index, split));
            index = split;
        }
        return chunks;
    }

    /// <summary>The start of the lowest-RMS window of <paramref name="width"/> samples, stepping a window at a time and leaving the last partial
    /// step out (so the stretch's final window is never a candidate); the first of equal windows wins.</summary>
    private static int QuietestWindowStart(ReadOnlySpan<float> audio, int start, int end, int width)
    {
        int length = end - start;
        if (length <= width)
        {
            return (start + end) / 2;
        }

        float lowest = float.PositiveInfinity;
        int quietest = start;
        int upper = length - width;
        for (int i = 0; i < upper; i += width)
        {
            ReadOnlySpan<float> window = audio.Slice(start + i, width);
            float sum = 0f;
            for (int k = 0; k < window.Length; k++)
            {
                sum += window[k] * window[k];
            }
            float energy = MathF.Sqrt(sum / width);
            if (energy < lowest)
            {
                lowest = energy;
                quietest = start + i;
            }
        }
        return quietest;
    }
}
