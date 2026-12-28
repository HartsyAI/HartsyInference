using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>A 2-D convolution that is causal in time and same-padded in width, stride 1, over a <see cref="FrameMajor"/>
/// sequence. The last <c>kT - 1</c> input steps of each lane are carried between calls in a history the caller owns,
/// zero at the start of a stream, as <c>semicausal</c> (stride 1) and <c>causal</c> padding define it.</summary>
/// <remarks>Every output step is its own batch item over a gathered <c>[kT, width]</c> window, so its arithmetic does
/// not depend on how the stream is chunked. Owns its weights.</remarks>
internal sealed class StreamingCausalConv2d : IDisposable
{
    private readonly Tensor _weight;
    private readonly Tensor? _bias;
    private int _disposed;

    /// <param name="weight"><c>[C_out, C_in, kT, kW]</c> F32 with an odd <c>kW</c>; taken over.</param>
    /// <param name="bias"><c>[C_out]</c> F32 or null; taken over.</param>
    public StreamingCausalConv2d(Tensor weight, Tensor? bias)
    {
        ArgumentNullException.ThrowIfNull(weight);
        if (weight.Shape.Rank != 4 || weight.DType != DType.F32)
            throw new ArgumentException($"The weight is F32 [C_out, C_in, kT, kW], not {weight.Shape} {weight.DType.Name}.", nameof(weight));
        if (weight.Shape[3] % 2 == 0)
            throw new NotSupportedException($"Same padding in width needs an odd kernel width, not {weight.Shape[3]}.");
        if (bias is not null && (bias.ElementCount != weight.Shape[0] || bias.DType != DType.F32))
            throw new ArgumentException($"The bias is F32 [{weight.Shape[0]}], not {bias.Shape}.", nameof(bias));
        _weight = weight;
        _bias = bias;
    }

    /// <summary>Output channels.</summary>
    public int OutChannels => (int)_weight.Shape[0];

    /// <summary>Input channels.</summary>
    public int InChannels => (int)_weight.Shape[1];

    /// <summary>Kernel extent in time.</summary>
    public int KernelTime => (int)_weight.Shape[2];

    /// <summary>Input steps carried per lane between calls.</summary>
    public int HistoryFrames => KernelTime - 1;

    /// <summary>The tensors the backend reads.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _bias is null ? [_weight] : [_weight, _bias];

    /// <summary>A zero history for a stream of <paramref name="lanes"/> lanes and <paramref name="width"/> positions, or null
    /// when the kernel is one step long. The caller owns it.</summary>
    public Tensor? CreateHistory(IBackend backend, int lanes, int width)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (HistoryFrames == 0)
            return null;
        Tensor history = new(new TensorShape((long)HistoryFrames * lanes, InChannels, 1, width), DType.F32);
        try
        {
            backend.Fill(history, 0f);
            return history;
        }
        catch
        {
            history.Dispose();
            throw;
        }
    }

    /// <summary>Convolves <paramref name="input"/> and advances <paramref name="history"/> past it. The caller owns the
    /// result.</summary>
    public Tensor Forward(IBackend backend, Tensor input, Tensor? history, int lanes)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int frames = FrameMajor.Frames(input, lanes, nameof(input));
        long channels = input.Shape[1], width = input.Shape[3], rows = input.Shape[0];
        if (channels != InChannels)
            throw new ArgumentException($"The input has {channels} channels; the kernel takes {InChannels}.", nameof(input));
        Tensor output = new(new TensorShape(rows, OutChannels, 1, width), DType.F32);
        int padWidth = (int)(_weight.Shape[3] - 1) / 2;
        if (HistoryFrames == 0)
        {
            backend.Conv2D(output, input, _weight, _bias, 1, 1, 0, padWidth);
            return output;
        }

        long historyRows = (long)HistoryFrames * lanes;
        if (history is null || history.Shape[0] != historyRows || history.Shape[1] != channels || history.Shape[3] != width)
            throw new ArgumentException($"The history is [{historyRows}, {channels}, 1, {width}], not {history?.Shape}.", nameof(history));
        using Tensor joined = new(new TensorShape(historyRows + rows, channels, 1, width), DType.F32);
        backend.Concat(joined, [history, input], 0);
        using Tensor windows = new(new TensorShape(rows, channels, KernelTime, width), DType.F32);
        long row = channels * width;
        StridedView source = new([rows, channels, KernelTime, width], [row, width, lanes * row, 1]);
        backend.CopyStrided(windows, joined, StridedCopySpec.Gather(source));
        backend.Conv2D(output, windows, _weight, _bias, 1, 1, 0, padWidth);
        FrameMajor.CopyRows(backend, history, 0, joined, (long)frames * lanes, historyRows);
        return output;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _weight.Dispose();
        _bias?.Dispose();
    }
}
