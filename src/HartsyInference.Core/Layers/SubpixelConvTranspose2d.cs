using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers;

/// <summary>A 2D transposed convolution run as a plain convolution with one output channel for each of the <c>strideH · strideW</c> samples
/// an input position grows into, and a rearrangement that puts those samples next to each other. The sums are the same; the plain
/// convolution is the one every backend has a fast route for, while <see cref="IBackend.ConvTranspose2d"/> is a direct loop on CUDA.</summary>
/// <remarks>For layers whose output is exactly the input times the stride (<c>kernel - 2 · pad == stride</c>), the usual upsampling layer of
/// a decoder. Owns its rearranged F32 weights; the ones it is built from may be disposed.</remarks>
public sealed class SubpixelConvTranspose2d : IDisposable
{
    private readonly Tensor _kernel;
    private readonly Tensor? _bias;
    private readonly int _strideH, _strideW, _radiusH, _radiusW;
    private int _disposed;

    /// <param name="weight"><c>[C_in, C_out, kH, kW]</c>, F32, as <see cref="IBackend.ConvTranspose2d"/> takes it.</param>
    /// <param name="bias"><c>[C_out]</c>, F32.</param>
    public SubpixelConvTranspose2d(Tensor weight, Tensor? bias, int strideH, int strideW, int padH, int padW)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strideH);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strideW);
        if (weight.Shape.Rank != 4) throw new ArgumentException($"The weight is [C_in, C_out, kH, kW], not {weight.Shape}.", nameof(weight));
        if (weight.DType != DType.F32 || (bias is not null && bias.DType != DType.F32))
            throw new NotSupportedException("A subpixel transposed convolution takes F32 weights.");
        int outer = (int)weight.Shape[1], height = (int)weight.Shape[2], width = (int)weight.Shape[3];
        if (height - 2 * padH != strideH || width - 2 * padW != strideW)
        {
            throw new NotSupportedException(
                $"A kernel of {height}x{width} with padding {padH},{padW} does not grow its input by exactly the stride {strideH},{strideW}.");
        }
        if (bias is not null && bias.ElementCount != outer)
            throw new ArgumentException($"The bias has {bias.ElementCount} values for {outer} channels.", nameof(bias));
        Channels = outer;
        (_strideH, _strideW) = (strideH, strideW);
        (_radiusH, _radiusW) = (Radius(height, strideH, padH), Radius(width, strideW, padW));
        _kernel = Phases(weight, padH, padW);
        try
        {
            _bias = bias is null ? null : Repeated(bias, strideH * strideW);
        }
        catch
        {
            _kernel.Dispose();
            throw;
        }
    }

    /// <summary>Output channels.</summary>
    public int Channels { get; }

    /// <summary>The tensors the backend multiplies with.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _bias is null ? [_kernel] : [_kernel, _bias];

    /// <summary>Upsamples <c>[N, C_in, rows, columns]</c> F32 to <c>[N, C_out, rows · strideH, columns · strideW]</c>. The caller owns the
    /// result and keeps <paramref name="input"/>.</summary>
    public Tensor Forward(IBackend backend, Tensor input)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(input);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (input.Shape.Rank != 4 || input.Shape[1] != _kernel.Shape[1])
            throw new ArgumentException($"The input is [N, {_kernel.Shape[1]}, rows, columns], not {input.Shape}.", nameof(input));
        if (input.DType != DType.F32) throw new NotSupportedException($"The input is F32, not {input.DType.Name}.");
        int rows = (int)input.Shape[2], columns = (int)input.Shape[3], wide = columns * _strideW;
        long batch = input.Shape[0], planes = batch * Channels;
        Tensor current = new(new TensorShape(batch, _kernel.Shape[0], rows, columns), DType.F32);
        try
        {
            backend.Conv2D(current, input, _kernel, _bias, 1, 1, _radiusH, _radiusW);
        }
        catch
        {
            current.Dispose();
            throw;
        }
        if (_strideW > 1)
        {
            current = Rearranged(current, new TensorShape(planes * _strideH, _strideW, (long)rows * columns),
                new TensorShape(planes * _strideH, (long)rows * columns, _strideW), (to, from) => backend.Transpose2D(to, from, _strideW, rows * columns));
        }
        if (_strideH > 1)
        {
            current = Rearranged(current, new TensorShape(planes, _strideH, rows, wide),
                new TensorShape(planes, rows, _strideH, wide), (to, from) => backend.Permute0213(to, from, _strideH, rows, wide));
        }
        return Reshaped(current, new TensorShape(batch, Channels, (long)rows * _strideH, wide));
    }

    /// <summary><see cref="Tensor.IntoShape"/>, which keeps the input when it fails; here nobody else would release it.</summary>
    private static Tensor Reshaped(Tensor input, TensorShape shape)
    {
        try
        {
            return input.IntoShape(shape);
        }
        catch
        {
            input.Dispose();
            throw;
        }
    }

    /// <summary>Reads <paramref name="input"/> under another shape and writes its values in another order. Takes over the input.</summary>
    private static Tensor Rearranged(Tensor input, TensorShape from, TensorShape to, Action<Tensor, Tensor> run)
    {
        using Tensor source = Reshaped(input, from);
        Tensor output = new(to, DType.F32);
        try
        {
            run(output, source);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _kernel.Dispose();
        _bias?.Dispose();
    }

    /// <summary>How many input positions away a weight reaches from the position whose samples it adds to.</summary>
    private static int Radius(int size, int stride, int pad) => Math.Max((stride - 1 + pad) / stride, (size - 1 - pad) / stride);

    private Tensor Phases(Tensor weight, int padH, int padW)
    {
        int inner = (int)weight.Shape[0], height = (int)weight.Shape[2], width = (int)weight.Shape[3];
        int tapsH = 2 * _radiusH + 1, tapsW = 2 * _radiusW + 1, taps = tapsH * tapsW, phases = _strideH * _strideW;
        ReadOnlySpan<float> from = weight.AsReadOnlySpan<float>();
        Tensor result = HostF32(new TensorShape((long)Channels * phases, inner, tapsH, tapsW), out Span<float> to);
        to.Clear();
        long step = (long)Channels * height * width;
        for (int channel = 0; channel < Channels; channel++)
        {
            for (int phase = 0; phase < phases; phase++)
            {
                for (int tap = 0; tap < taps; tap++)
                {
                    int y = phase / _strideW + padH - _strideH * (tap / tapsW - _radiusH);
                    int x = phase % _strideW + padW - _strideW * (tap % tapsW - _radiusW);
                    if (y < 0 || y >= height || x < 0 || x >= width) continue;
                    long target = ((long)channel * phases + phase) * inner * taps + tap, source = ((long)channel * height + y) * width + x;
                    for (int i = 0; i < inner; i++) to[checked((int)(target + (long)i * taps))] = from[checked((int)(source + i * step))];
                }
            }
        }
        return result;
    }

    private static Tensor Repeated(Tensor values, int times)
    {
        ReadOnlySpan<float> from = values.AsReadOnlySpan<float>();
        Tensor result = HostF32(new TensorShape(values.ElementCount * times), out Span<float> to);
        for (int i = 0; i < from.Length; i++) to.Slice(i * times, times).Fill(from[i]);
        return result;
    }

    /// <summary>A new F32 tensor and its host memory, which is allocated here and can fail; the tensor does not outlive that.</summary>
    private static Tensor HostF32(TensorShape shape, out Span<float> values)
    {
        Tensor tensor = new(shape, DType.F32);
        try
        {
            values = tensor.AsSpan<float>();
            return tensor;
        }
        catch
        {
            tensor.Dispose();
            throw;
        }
    }
}
