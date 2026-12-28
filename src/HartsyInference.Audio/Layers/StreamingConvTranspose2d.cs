using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>A 2-D transposed convolution that is causal in time over a <see cref="FrameMajor"/> sequence: each input step
/// grows into <c>strideT</c> output steps, and the last <c>kT - strideT</c> rows of its <c>kT</c>-row contribution are
/// carried to the next call as an overlap-add tail the caller owns. Width is upsampled by <c>strideW</c> to exactly
/// <c>width · strideW</c> positions, cropping <c>cropLeft</c> at the start and the rest at the end.</summary>
/// <remarks>Each step's contribution is its own batch item, and the overlap-add adds them in time order onto the tail,
/// so the result does not depend on how the stream is chunked. The bias is added after the overlap-add, once per
/// output step. Owns its weights.</remarks>
internal sealed class StreamingConvTranspose2d : IDisposable
{
    private readonly Tensor _weight;
    private readonly Tensor? _bias;
    private readonly int _strideTime, _strideWidth, _cropLeft;
    private int _disposed;

    /// <param name="weight"><c>[C_in, C_out, kT, kW]</c> F32, as <see cref="IBackend.ConvTranspose2d"/> takes it; taken
    /// over.</param>
    /// <param name="bias"><c>[C_out]</c> F32 or null; taken over.</param>
    public StreamingConvTranspose2d(Tensor weight, Tensor? bias, int strideTime, int strideWidth, int cropLeft)
    {
        ArgumentNullException.ThrowIfNull(weight);
        if (weight.Shape.Rank != 4 || weight.DType != DType.F32)
            throw new ArgumentException($"The weight is F32 [C_in, C_out, kT, kW], not {weight.Shape} {weight.DType.Name}.", nameof(weight));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strideTime);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strideWidth);
        if (weight.Shape[2] < strideTime)
            throw new NotSupportedException($"A time kernel of {weight.Shape[2]} shorter than its stride {strideTime} leaves gaps.");
        if (cropLeft < 0 || cropLeft >= weight.Shape[3])
            throw new ArgumentOutOfRangeException(nameof(cropLeft), cropLeft, "The crop must be inside the kernel width.");
        if (bias is not null && (bias.ElementCount != weight.Shape[1] || bias.DType != DType.F32))
            throw new ArgumentException($"The bias is F32 [{weight.Shape[1]}], not {bias.Shape}.", nameof(bias));
        _weight = weight;
        _bias = bias;
        (_strideTime, _strideWidth, _cropLeft) = (strideTime, strideWidth, cropLeft);
    }

    /// <summary>Input channels.</summary>
    public int InChannels => (int)_weight.Shape[0];

    /// <summary>Output channels.</summary>
    public int OutChannels => (int)_weight.Shape[1];

    /// <summary>Output steps carried per lane between calls.</summary>
    public int TailFrames => (int)_weight.Shape[2] - _strideTime;

    /// <summary>The tensors the backend reads.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _bias is null ? [_weight] : [_weight, _bias];

    /// <summary>The left crop of a <c>same</c>-padded transposed convolution (output exactly <c>input · stride</c>), in
    /// the TensorFlow and sequence-layers convention: the explicit padding of the dilated input is
    /// <c>k - 1</c> when <c>stride &gt; k - 1</c>, else <c>ceil((k + stride - 2) / 2)</c>, and the crop is its complement.</summary>
    public static int SameCropLeft(int kernel, int stride)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernel);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        int padLeft = stride > kernel - 1 ? kernel - 1 : (kernel + stride - 1) / 2;
        return kernel - 1 - padLeft;
    }

    /// <summary>A zero tail for a stream of <paramref name="lanes"/> lanes and <paramref name="width"/> input positions,
    /// or null when the kernel leaves none. The caller owns it.</summary>
    public Tensor? CreateTail(IBackend backend, int lanes, int width)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (TailFrames == 0)
            return null;
        Tensor tail = new(new TensorShape((long)TailFrames * lanes, OutChannels, 1, (long)width * _strideWidth), DType.F32);
        try
        {
            backend.Fill(tail, 0f);
            return tail;
        }
        catch
        {
            tail.Dispose();
            throw;
        }
    }

    /// <summary>Upsamples <paramref name="input"/> and advances <paramref name="tail"/> past it. The caller owns the
    /// result.</summary>
    public Tensor Forward(IBackend backend, Tensor input, Tensor? tail, int lanes)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int frames = FrameMajor.Frames(input, lanes, nameof(input));
        if (input.Shape[1] != InChannels)
            throw new ArgumentException($"The input has {input.Shape[1]} channels; the kernel takes {InChannels}.", nameof(input));
        int kernelTime = (int)_weight.Shape[2];
        long width = input.Shape[3] * _strideWidth, plane = OutChannels * width;
        long tailRows = (long)TailFrames * lanes, outRows = (long)frames * _strideTime * lanes;
        if (tailRows > 0 && (tail is null || tail.Shape[0] != tailRows || tail.Shape[1] != OutChannels || tail.Shape[3] != width))
            throw new ArgumentException($"The tail is [{tailRows}, {OutChannels}, 1, {width}], not {tail?.Shape}.", nameof(tail));

        using Tensor parts = new(new TensorShape(input.Shape[0], OutChannels, kernelTime, width), DType.F32);
        // A one-row input yields all kT rows, uncropped in time; the width crop is cropLeft, the output width the rest.
        backend.ConvTranspose2d(parts, input, _weight, null, _strideTime, _strideWidth, 0, _cropLeft);
        using Tensor sum = new(new TensorShape(outRows + tailRows, OutChannels, 1, width), DType.F32);
        backend.Fill(sum, 0f);
        if (tailRows > 0)
            FrameMajor.CopyRows(backend, sum, 0, tail!, 0, tailRows);
        // Kernel rows from last to first add the steps in time order, so a split stream sums in the same order.
        for (int k = kernelTime - 1; k >= 0; k--)
        {
            StridedView to = new([frames, lanes, OutChannels, width], [_strideTime * lanes * plane, plane, width, 1],
                k * lanes * plane);
            StridedView from = new([frames, lanes, OutChannels, width],
                [lanes * OutChannels * kernelTime * width, OutChannels * kernelTime * width, kernelTime * width, 1], k * width);
            backend.AccumulateStrided(sum, parts, new StridedCopySpec(to, from));
        }

        Tensor output = new(new TensorShape(outRows, OutChannels, 1, width), DType.F32);
        FrameMajor.CopyRows(backend, output, 0, sum, 0, outRows);
        if (tailRows > 0)
            FrameMajor.CopyRows(backend, tail!, 0, sum, outRows, tailRows);
        if (_bias is not null)
            FrameMajor.AddChannelBias(backend, output, _bias);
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
