using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The step BiRefNet-v2 is made of: a same-size convolution (depthwise when its weight has one input channel per output), then, where the checkpoint
/// has them, a LayerNorm over the channels and a GELU.</summary>
/// <param name="gelu">Whether the step ends in the exact GELU.</param>
/// <param name="dilation">Distance between the kernel's taps.</param>
/// <param name="normEps">Upstream's own norm uses 1e-6; its plain <c>nn.LayerNorm</c>s use 1e-5.</param>
internal sealed class BiRefNetV2Conv(bool gelu = false, int dilation = 1, float normEps = 1e-6f)
{
    private Tensor? _weight, _bias, _normW, _normB;

    /// <summary>Loads <paramref name="conv"/>'s weight and bias (if any) and, when <paramref name="norm"/> is given, that norm. A linear layer's
    /// <c>[out, in]</c> weight loads as a 1×1 convolution.</summary>
    public BiRefNetV2Conv Load(IReadOnlyDictionary<string, Tensor> w, string conv, string? norm, BiRefNetWeights weights)
    {
        Tensor weight = w[$"{conv}.weight"];
        // The linear layers are the feed-forward ones of the context branches, a few KB each, so their reshaped copy costs nothing.
        if (weight.Shape.Rank == 2)
        {
            TensorShape shape = new(weight.Shape[0], weight.Shape[1], 1, 1);
            _weight = weights.Transform(weight, shape, t => t.CastTo(DType.F32).IntoShape(shape));
        }
        else _weight = weights.Take(weight);
        _bias = w.TryGetValue($"{conv}.bias", out Tensor? bias) ? weights.Take(bias) : null;
        if (norm is null) return this;
        _normW = weights.Take(w[$"{norm}.weight"]);
        _normB = weights.Take(w[$"{norm}.bias"]);
        return this;
    }

    /// <summary>Output channels.</summary>
    public int Channels => (int)_weight!.Shape[0];

    /// <summary>Runs the step on <paramref name="x"/> <c>[1,C,H,W]</c>; the caller disposes the result.</summary>
    public Tensor Forward(IBackend backend, Tensor x)
    {
        Tensor o = dilation == 1 ? Convolve(backend, x) : ConvolveDilated(backend, x);
        if (_normW is not null)
        {
            Tensor normed = Normalize(backend, o, _normW, _normB!, normEps);
            o.Dispose();
            o = normed;
        }
        if (gelu) backend.GeluErf(o, o);
        return o;
    }

    /// <summary>LayerNorm over the channels of an NCHW map.</summary>
    public static Tensor Normalize(IBackend backend, Tensor x, Tensor weight, Tensor bias, float eps)
    {
        Tensor o = new(x.Shape, DType.F32);
        backend.NormModulate(NormModulateCall.Channel(o, x, NormKind.LayerNorm, eps).WithAffine(weight, bias));
        return o;
    }

    private Tensor Convolve(IBackend backend, Tensor x)
    {
        int pad = (int)_weight!.Shape[2] / 2;
        Tensor o = new(new TensorShape(x.Shape[0], Channels, x.Shape[2], x.Shape[3]), DType.F32);
        if (_weight.Shape[1] == 1 && x.Shape[1] == Channels && Channels > 1)
            backend.Conv2dDepthwise(o, x, _weight, _bias, 1, 1, pad, pad);
        else
            backend.Conv2D(o, x, _weight, _bias, 1, 1, pad, pad);
        return o;
    }

    /// <summary>A dilated convolution through the plain one: every <c>dilation</c>-th row and column forms its own small image, on which the dilated taps are
    /// neighbours. The images run as one batch, and zeros fill the map up to a multiple of the dilation.</summary>
    private Tensor ConvolveDilated(IBackend backend, Tensor x)
    {
        long c = x.Shape[1], h = x.Shape[2], w = x.Shape[3], d = dilation, rows = (h + d - 1) / d, columns = (w + d - 1) / d;
        using Tensor padded = new(new TensorShape(1, c, rows * d, columns * d), DType.F32);
        backend.Pad(padded, x, new PadSpec(PadMode.Zero, [0, 0, 0, 0], [0, 0, rows * d - h, columns * d - w]));
        using Tensor images = new(new TensorShape(d * d, c, rows, columns), DType.F32);
        backend.CopyStrided(images, padded, StridedCopySpec.Gather(StridedView.Of([c, rows, d, columns, d]).Permute([2, 4, 0, 1, 3])));
        using Tensor convolved = Convolve(backend, images);
        using Tensor whole = new(new TensorShape(1, Channels, rows * d, columns * d), DType.F32);
        backend.CopyStrided(whole, convolved, StridedCopySpec.Scatter(StridedView.Of([Channels, rows, d, columns, d]).Permute([2, 4, 0, 1, 3])));
        Tensor o = new(new TensorShape(1, Channels, h, w), DType.F32);
        backend.CopyStrided(o, whole, StridedCopySpec.Gather(StridedView.Of(whole.Shape).Slice(2, 0, h).Slice(3, 0, w)));
        return o;
    }
}
