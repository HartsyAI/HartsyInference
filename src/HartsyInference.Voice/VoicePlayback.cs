namespace HartsyInference.Voice;

/// <summary>Paces one session's output, rejecting samples from interrupted turns before delivery.</summary>
public static class VoicePlayback
{
    /// <summary>Reads at most one turn into a reusable buffer.</summary>
    public delegate int ReadSamples(Span<float> samples, out int turnId);

    /// <summary>Delivers 20 ms frames, including empty ticks for hosts with stream idle deadlines.
    /// The sink may use the memory until it completes. A slow sink applies backpressure.</summary>
    public static async Task PumpAsync(ReadSamples read, int sampleRate, Func<int> flushedThrough,
        Func<ReadOnlyMemory<float>, int, Task> deliver, CancellationToken cancel, TimeSpan? interval = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(sampleRate, 50);
        float[] buffer = new float[sampleRate / 50];
        TimeSpan delay = interval ?? TimeSpan.FromMilliseconds(20);
        if (delay <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(interval));
        while (!cancel.IsCancellationRequested)
        {
            await Task.Delay(delay, cancel).ConfigureAwait(false);
            int count = read(buffer, out int turnId);
            if (turnId != 0 && turnId <= flushedThrough()) count = 0;
            cancel.ThrowIfCancellationRequested();
            await deliver(buffer.AsMemory(0, count), turnId).ConfigureAwait(false);
        }
    }
}
