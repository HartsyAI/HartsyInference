using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Modulated deformable convolution (DCNv2, stride 1, dilation 1) as the upstream <c>DeformableConv2d</c> runs it: an offset conv and a
/// modulator conv predict the sampling shift and mask of every kernel tap, the input is bilinearly sampled at the shifted positions (zero outside the
/// image, per corner) and scaled by the mask, and the samples are contracted with the regular kernel. The samples of several taps are stacked as
/// channels, so the contraction is a 1×1 convolution; a large map takes its taps in passes. The regular conv's BatchNorm is folded at load, so the
/// output is the post-BN pre-activation map.</summary>
/// <param name="maxPassElements">Sampled values held at once; more taps than that take several passes.</param>
internal sealed class BiRefNetDeformConv(int kernel, int pad, long maxPassElements = 64L << 20)
{
    private const float BatchNormEps = 1e-5f;

    private static readonly GridSampleSpec _sampling = new(GridSampleCoordinates.Pixels, GridSamplePadding.Zeros);

    private Tensor? _offsetW, _offsetB, _modulatorW, _modulatorB, _contractW, _contractB;

    /// <summary>Loads <c>{prefix}.atrous_conv.{offset_conv,modulator_conv,regular_conv}</c> and folds <c>{prefix}.bn</c> into the regular conv.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, BiRefNetWeights weights)
    {
        _offsetW = weights.Take(w[$"{prefix}.atrous_conv.offset_conv.weight"]);
        Tensor offsets = w[$"{prefix}.atrous_conv.offset_conv.bias"];
        if (offsets.ElementCount != 2L * kernel * kernel)
            throw new InvalidDataException($"Invalid BiRefNet offset count for {prefix}.");
        _offsetB = weights.Transform(offsets, offsets.Shape, TapPositions, widenFirst: true);
        _modulatorW = weights.Take(w[$"{prefix}.atrous_conv.modulator_conv.weight"]);
        _modulatorB = weights.Take(w[$"{prefix}.atrous_conv.modulator_conv.bias"]);
        // Channel c · kernel² + tap of the stacked samples is the regular kernel's element (c, tap).
        TensorShape regular = w[$"{prefix}.atrous_conv.regular_conv.weight"].Shape;
        (_contractW, _contractB) = weights.Fold(w, $"{prefix}.atrous_conv.regular_conv", $"{prefix}.bn", BatchNormEps,
            new TensorShape(regular[0], checked(regular[1] * kernel * kernel), 1, 1));
    }

    /// <summary>Runs the layer on <paramref name="x"/> <c>[1,C,H,W]</c>; returns <c>[1,OC,H,W]</c>.</summary>
    public Tensor Forward(IBackend backend, Tensor x)
    {
        int channels = (int)x.Shape[1], h = (int)x.Shape[2], w = (int)x.Shape[3], taps = kernel * kernel;
        using Tensor offset = BiRefNetOps.Conv(backend, x, _offsetW!, _offsetB, pad);
        using Tensor modulatorLogits = BiRefNetOps.Conv(backend, x, _modulatorW!, _modulatorB, pad);
        using Tensor gate = BiRefNetOps.Sigmoid(backend, modulatorLogits);
        using Tensor modulator = new(gate.Shape, DType.F32);
        backend.Scale(modulator, gate, 2f);
        using Tensor pixels = PixelPositions(h, w);

        int perPass = (int)Math.Clamp(maxPassElements / ((long)channels * h * w), 1, taps);
        Tensor? output = null;
        for (int first = 0; first < taps; first += perPass)
        {
            int count = Math.Min(perPass, taps - first);
            using Tensor grid = new(new TensorShape(1, count * h, w, 2), DType.F32);
            StridedView xy = StridedView.Of([count, h, w, 2]), shifts = StridedView.Of([taps, 2, h, w]).Slice(0, first, count);
            backend.CopyStrided(grid, offset, new StridedCopySpec(xy.Select(3, 1), shifts.Select(1, 0)));   // offset channel 2k is tap k's y
            backend.CopyStrided(grid, offset, new StridedCopySpec(xy.Select(3, 0), shifts.Select(1, 1)));
            backend.AccumulateStrided(grid, pixels, new StridedCopySpec(xy, StridedView.Of([h, w, 2]).Broadcast(0, count)));

            Tensor samples = new(new TensorShape(1, channels, count * h, w), DType.F32);
            using (Tensor mask = new(new TensorShape(1, count, h, w), DType.F32))
            {
                StridedCopies.SliceAxis(backend, mask, modulator, 1, first, count);
                backend.GridSample2D(samples, x, grid, _sampling, mask);
            }
            samples = samples.IntoShape(new TensorShape(1, channels * count, h, w));
            Tensor part = Contract(backend, samples, channels, first, count);
            samples.Dispose();
            if (output is null)
            {
                output = part;
                continue;
            }
            Tensor sum = BiRefNetOps.Add(backend, output, part);
            output.Dispose();
            part.Dispose();
            output = sum;
        }
        return output!;
    }

    /// <summary>The kernel's share of taps <paramref name="first"/>… applied to their stacked samples; the first pass carries the bias.</summary>
    private Tensor Contract(IBackend backend, Tensor samples, int channels, int first, int count)
    {
        int taps = kernel * kernel;
        Tensor? bias = first == 0 ? _contractB : null;
        if (count == taps) return BiRefNetOps.Conv(backend, samples, _contractW!, bias, pad: 0);
        long outputs = _contractW!.Shape[0];
        using Tensor share = new(new TensorShape(outputs, channels * count, 1, 1), DType.F32);
        backend.CopyStrided(share, _contractW, StridedCopySpec.Gather(StridedView.Of([outputs, channels, taps]).Slice(2, first, count)));
        return BiRefNetOps.Conv(backend, samples, share, bias, pad: 0);
    }

    /// <summary>The offset conv's bias plus each tap's fixed place in the kernel, so the conv predicts a position relative to the output pixel.</summary>
    private Tensor TapPositions(Tensor offsetBias)
    {
        Tensor bias = new(offsetBias.Shape, DType.F32);
        using Tensor? converted = offsetBias.DType == DType.F32 ? null : offsetBias.CastTo(DType.F32);
        ReadOnlySpan<float> source = (converted ?? offsetBias).AsReadOnlySpan<float>();
        Span<float> target = bias.AsSpan<float>();
        for (int tap = 0; tap < kernel * kernel; tap++)
        {
            target[2 * tap] = source[2 * tap] + (tap / kernel - pad);
            target[2 * tap + 1] = source[2 * tap + 1] + (tap % kernel - pad);
        }
        return bias;
    }

    /// <summary><c>(x, y)</c> of every output pixel, <c>[h, w, 2]</c>.</summary>
    private static Tensor PixelPositions(int h, int w)
    {
        Tensor positions = new(new TensorShape(h, w, 2), DType.F32);
        Span<float> xy = positions.AsSpan<float>();
        for (int i = 0; i < h * w; i++)
        {
            xy[2 * i] = i % w;
            xy[2 * i + 1] = i / w;
        }
        return positions;
    }
}
