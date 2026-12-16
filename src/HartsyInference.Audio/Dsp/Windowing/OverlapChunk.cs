namespace HartsyInference.Audio.Dsp.Windowing;

/// <summary>One piece of a long sequence that is processed in overlapping chunks and joined with hard cuts: the frames to process, and
/// those of them to keep.</summary>
/// <param name="Start">First frame to process.</param>
/// <param name="End">The frame after the last one to process.</param>
/// <param name="KeepFrom">First frame to keep, where the chunk before stopped.</param>
/// <param name="KeepTo">The frame after the last one to keep.</param>
public readonly record struct OverlapChunk(int Start, int End, int KeepFrom, int KeepTo)
{
    /// <summary>Covers <paramref name="frames"/> frames with chunks of <paramref name="chunk"/> that share <paramref name="overlap"/>
    /// with the next one. Every chunk but the last gives up the second half of that overlap.</summary>
    public static OverlapChunk[] Plan(int frames, int chunk, int overlap)
    {
        int[] starts = Starts(frames, chunk, overlap);
        OverlapChunk[] plan = new OverlapChunk[starts.Length];
        int kept = 0;
        for (int i = 0; i < plan.Length; i++)
        {
            int end = Math.Min(frames, starts[i] + chunk), keep = i == plan.Length - 1 ? end : end - overlap / 2;
            plan[i] = new OverlapChunk(starts[i], end, kept, keep);
            kept = keep;
        }
        return plan;
    }

    /// <summary>First frame of every chunk. A sequence no longer than one chunk is one chunk.</summary>
    /// <param name="fullLast">Moves the last chunk back so that it is full too. Without it every chunk shares exactly
    /// <paramref name="overlap"/> with the one before, and the last is as long as what is left.</param>
    public static int[] Starts(int frames, int chunk, int overlap, bool fullLast = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunk);
        ArgumentOutOfRangeException.ThrowIfNegative(overlap);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(overlap, chunk);
        int last = Math.Max(0, frames - chunk), step = chunk - overlap;
        int[] starts = new int[(last + step - 1) / step + 1];
        for (int i = 0; i < starts.Length; i++) starts[i] = fullLast ? Math.Min(i * step, last) : i * step;
        return starts;
    }
}
