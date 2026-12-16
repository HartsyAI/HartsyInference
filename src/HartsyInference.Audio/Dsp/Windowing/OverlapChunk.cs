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
        int step = chunk - overlap;
        if (fullLast)
        {
            return StartsByStep(frames, chunk, step);
        }

        long count = CountByStep(frames, chunk, step);
        if (count > Array.MaxLength)
        {
            throw new ArgumentOutOfRangeException(nameof(overlap), overlap, $"{count} chunks are more than an array holds.");
        }

        int[] plain = new int[count];
        for (int i = 0; i < plain.Length; i++) plain[i] = i * step;
        return plain;
    }

    /// <summary>How many chunks <see cref="StartsByStep"/> gives, in <see langword="long"/> so that a tiny step over a long sequence can be refused before the
    /// array is made.</summary>
    public static long CountByStep(int frames, int chunk, long step)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunk);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(step);
        long last = Math.Max(0, frames - chunk);
        return ((last + step - 1) / step) + 1;
    }

    /// <summary>First frame of every chunk of <paramref name="chunk"/> frames when each starts <paramref name="step"/> frames after the one before; a step
    /// longer than the chunk skips the frames in between. A tail that is left over gets one more chunk, moved back so that it is full and ends with the
    /// sequence; a sequence no longer than one chunk is one chunk.</summary>
    public static int[] StartsByStep(int frames, int chunk, long step)
    {
        long count = CountByStep(frames, chunk, step);
        if (count > Array.MaxLength)
        {
            throw new ArgumentOutOfRangeException(nameof(step), step, $"{count} chunks are more than an array holds.");
        }
        long last = Math.Max(0, frames - chunk);
        int[] starts = new int[count];
        for (long i = 0; i < count; i++)
        {
            starts[i] = (int)Math.Min(i * step, last);
        }
        return starts;
    }
}
