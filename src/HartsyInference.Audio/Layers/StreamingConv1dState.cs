using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Per-stream causal convolution input history and transposed convolution overlap.</summary>
internal sealed unsafe class StreamingConv1dState(int convolutionSlots, int transposeSlots) : IDisposable
{
    private readonly Tensor?[] _history = new Tensor?[convolutionSlots];
    private readonly Tensor?[] _overlap = new Tensor?[transposeSlots];
    private int _disposed;

    /// <summary>Prepends the previous samples, zero padding at the beginning of a stream.</summary>
    public Tensor Prepend(int slot, Tensor input, int historyLength)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentOutOfRangeException.ThrowIfNegative(historyLength);
        if (input.DType != DType.F32 || input.Shape.Rank != 3)
            throw new ArgumentException("Expected an F32 tensor [batch, channels, time].", nameof(input));
        if (historyLength == 0) return input;
        int batch = (int)input.Shape[0], channels = (int)input.Shape[1], length = (int)input.Shape[2];
        int total = checked(historyLength + length);
        Tensor? previous = _history[slot];
        if (previous is not null && !previous.Shape.Equals(new TensorShape(batch, channels, historyLength)))
            throw new InvalidOperationException("The convolution history shape changed within a stream.");
        Tensor combined = new(new TensorShape(batch, channels, total), DType.F32);
        Tensor next = new(new TensorShape(batch, channels, historyLength), DType.F32);
        float* src = (float*)input.DataPointer;
        float* dst = (float*)combined.DataPointer;
        float* prev = previous is null ? null : (float*)previous.DataPointer;
        float* tail = (float*)next.DataPointer;
        for (int row = 0; row < batch * channels; row++)
        {
            float* dest = dst + (long)row * total;
            if (prev is null) new Span<float>(dest, historyLength).Clear();
            else Buffer.MemoryCopy(prev + (long)row * historyLength, dest, historyLength * sizeof(float), historyLength * sizeof(float));
            Buffer.MemoryCopy(src + (long)row * length, dest + historyLength, length * sizeof(float), length * sizeof(float));
            Buffer.MemoryCopy(dest + length, tail + (long)row * historyLength, historyLength * sizeof(float), historyLength * sizeof(float));
        }
        previous?.Dispose();
        _history[slot] = next;
        return combined;
    }

    /// <summary>Adds and retains the unbiased overlap of a transposed convolution; consumes <paramref name="raw"/>.</summary>
    public Tensor SplitTranspose(int slot, Tensor raw, int outputLength, int overlapLength)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(raw);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outputLength);
        ArgumentOutOfRangeException.ThrowIfNegative(overlapLength);
        if (raw.DType != DType.F32 || raw.Shape.Rank != 3 || raw.Shape[2] != checked(outputLength + overlapLength))
            throw new ArgumentException("Expected an F32 tensor [batch, channels, outputLength + overlapLength].", nameof(raw));
        int batch = (int)raw.Shape[0], channels = (int)raw.Shape[1];
        int total = checked(outputLength + overlapLength);
        Tensor? previous = _overlap[slot];
        if (previous is not null && !previous.Shape.Equals(new TensorShape(batch, channels, overlapLength)))
            throw new InvalidOperationException("The convolution overlap shape changed within a stream.");
        if (overlapLength == 0) return raw;
        Tensor output = new(new TensorShape(batch, channels, outputLength), DType.F32);
        Tensor next = new(new TensorShape(batch, channels, overlapLength), DType.F32);
        float* src = (float*)raw.DataPointer;
        float* dst = (float*)output.DataPointer;
        float* prev = previous is null ? null : (float*)previous.DataPointer;
        float* tail = (float*)next.DataPointer;
        for (int row = 0; row < batch * channels; row++)
        {
            float* data = src + (long)row * total;
            if (prev is not null)
                for (int i = 0; i < overlapLength; i++) data[i] += prev[(long)row * overlapLength + i];
            Buffer.MemoryCopy(data, dst + (long)row * outputLength, outputLength * sizeof(float), outputLength * sizeof(float));
            Buffer.MemoryCopy(data + outputLength, tail + (long)row * overlapLength, overlapLength * sizeof(float), overlapLength * sizeof(float));
        }
        previous?.Dispose();
        raw.Dispose();
        _overlap[slot] = next;
        return output;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor? tensor in _history) tensor?.Dispose();
        foreach (Tensor? tensor in _overlap) tensor?.Dispose();
    }
}
