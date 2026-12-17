using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.SpectroStream;

/// <summary>The carried state of one SpectroStream decode stream: every causal convolution's input history, every
/// transposed convolution's overlap-add tail, the frames still withheld for the lookahead, and the inverse STFT's
/// overlap. Made by <see cref="SpectroStreamDecoder.CreateStream"/> and used with the backend it was made on; one
/// stream per audio stream, not thread-safe.</summary>
public sealed class SpectroStreamDecoderStream : IDisposable
{
    private int _disposed;

    internal SpectroStreamDecoderStream(Tensor?[] histories, Tensor?[] tails, int lookaheadFrames,
        StreamingIstft[] synthesizers, int bins)
    {
        Histories = histories;
        Tails = tails;
        LookaheadRemaining = lookaheadFrames;
        Synthesizers = synthesizers;
        Real = new float[bins + 1];
        Imaginary = new float[bins + 1];
        Hop = new float[synthesizers[0].HopLength];
    }

    /// <summary>STFT frames still to be zeroed before output starts.</summary>
    public int LookaheadRemaining { get; internal set; }

    /// <summary>Token frames decoded so far.</summary>
    public long FramesDecoded { get; internal set; }

    internal Tensor?[] Histories { get; }

    internal Tensor?[] Tails { get; }

    internal StreamingIstft[] Synthesizers { get; }

    internal float[] Real { get; }

    internal float[] Imaginary { get; }

    internal float[] Hop { get; }

    internal void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        foreach (Tensor? history in Histories) history?.Dispose();
        foreach (Tensor? tail in Tails) tail?.Dispose();
    }
}
