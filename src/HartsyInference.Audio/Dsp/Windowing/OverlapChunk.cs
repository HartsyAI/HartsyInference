namespace HartsyInference.Audio.Dsp.Windowing;

/// <summary>One piece of a long sequence that is decoded in overlapping chunks and joined with hard cuts: the frames to decode, and those of them to keep.</summary>
/// <param name="Start">First frame to decode.</param>
/// <param name="End">The frame after the last one to decode.</param>
/// <param name="KeepFrom">First frame to keep, where the chunk before stopped.</param>
/// <param name="KeepTo">The frame after the last one to keep.</param>
public readonly record struct OverlapChunk(int Start, int End, int KeepFrom, int KeepTo)
{
    /// <summary>Covers <paramref name="frames"/> frames with chunks of <paramref name="chunk"/> that share <paramref name="overlap"/> with the next one. Every chunk but the last gives
    /// up the second half of that overlap; the last is moved back so that it is full too, and a sequence shorter than one chunk is decoded at its own length.</summary>
    public static OverlapChunk[] Plan(int frames, int chunk, int overlap)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunk);
        ArgumentOutOfRangeException.ThrowIfNegative(overlap);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(overlap, chunk);
        int last = Math.Max(0, frames - chunk), step = chunk - overlap, kept = 0;
        OverlapChunk[] plan = new OverlapChunk[(last + step - 1) / step + 1];
        for (int i = 0; i < plan.Length; i++)
        {
            int start = Math.Min(i * step, last), end = Math.Min(frames, start + chunk), keep = start == last ? end : end - overlap / 2;
            plan[i] = new OverlapChunk(start, end, kept, keep);
            kept = keep;
        }
        return plan;
    }
}
