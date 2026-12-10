using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Tensor helpers the BiRefNet modules share: NCHW conv / bilinear / concat / activation calls routed
/// through <see cref="IBackend"/>, the channel-broadcast multiply, and the upstream <c>image2patches</c> split.
/// Every helper returns a fresh tensor the caller disposes.</summary>
internal static class BiRefNetOps
{
    /// <summary>Stride-1 convolution with symmetric zero padding; output size follows the kernel.</summary>
    public static Tensor Conv(IBackend backend, Tensor x, Tensor w, Tensor? b, int pad)
    {
        int k = (int)w.Shape[2];
        int oh = (int)x.Shape[2] + 2 * pad - k + 1, ow = (int)x.Shape[3] + 2 * pad - k + 1;
        Tensor o = new(new TensorShape(1, (int)w.Shape[0], oh, ow), DType.F32);
        backend.Conv2D(o, x, w, b, 1, 1, pad, pad);
        return o;
    }

    /// <summary>Elementwise ReLU into a fresh tensor (a zero-slope LeakyReLU).</summary>
    public static Tensor Relu(IBackend backend, Tensor x)
    {
        Tensor o = new(x.Shape, DType.F32);
        backend.LeakyRelu(o, x, 0f);
        return o;
    }

    /// <summary>Elementwise sigmoid into a fresh tensor.</summary>
    public static Tensor Sigmoid(IBackend backend, Tensor x)
    {
        Tensor o = new(x.Shape, DType.F32);
        backend.Sigmoid(o, x);
        return o;
    }

    /// <summary>Elementwise sum into a fresh tensor.</summary>
    public static Tensor Add(IBackend backend, Tensor a, Tensor b)
    {
        Tensor o = new(a.Shape, DType.F32);
        backend.Add(o, a, b);
        return o;
    }

    /// <summary>Bilinear resize with <c>align_corners=True</c>, the mode every upstream <c>F.interpolate</c> call uses.</summary>
    public static Tensor Resize(IBackend backend, Tensor x, int h, int w)
    {
        Tensor o = new(new TensorShape(1, (int)x.Shape[1], h, w), DType.F32);
        backend.InterpolateBilinear2D(o, x, alignCorners: true);
        return o;
    }

    /// <summary>Channel concatenation of same-size NCHW tensors, in argument order.</summary>
    public static Tensor Concat(IBackend backend, params Tensor[] parts)
    {
        int channels = 0;
        foreach (Tensor part in parts) channels += (int)part.Shape[1];
        Tensor o = new(new TensorShape(1, channels, (int)parts[0].Shape[2], (int)parts[0].Shape[3]), DType.F32);
        backend.Concat(o, parts, 1);
        return o;
    }

    /// <summary>The mean of every channel of <paramref name="x"/> <c>[1,C,H,W]</c>: <c>[1,C]</c>.</summary>
    public static Tensor GlobalMean(IBackend backend, Tensor x)
    {
        long channels = x.Shape[1], positions = x.Shape[2] * x.Shape[3];
        using Tensor average = new(new TensorShape(1, positions), DType.F32);
        average.AsSpan<float>().Fill(1f / positions);
        using Tensor planes = new(new TensorShape(channels, positions), DType.F32);
        backend.CopyStrided(planes, x, StridedCopySpec.Gather(StridedView.Of(planes.Shape)));
        Tensor mean = new(new TensorShape(channels, 1), DType.F32);
        backend.Linear(mean, planes, average, null);
        return mean.IntoShape(new TensorShape(1, channels));
    }

    /// <summary>One value per channel, <paramref name="values"/> of C elements, at every position of <c>[1,C,h,w]</c>: the align-corners resize of a 1×1 map.</summary>
    public static Tensor Spread(IBackend backend, Tensor values, int h, int w)
    {
        Tensor o = new(new TensorShape(1, values.ElementCount, h, w), DType.F32);
        backend.CopyStrided(o, values, StridedCopySpec.Gather(StridedView.VectorAlong([values.ElementCount, h, w], 0)));
        return o;
    }

    /// <summary>Multiplies every channel of <paramref name="x"/> <c>[1,C,H,W]</c> by the single-channel map <paramref name="gate"/> <c>[1,1,H,W]</c>.</summary>
    public static Tensor MulBroadcastGate(IBackend backend, Tensor x, Tensor gate)
    {
        long c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        using Tensor gates = new(x.Shape, DType.F32);
        backend.CopyStrided(gates, gate, StridedCopySpec.Gather(StridedView.Of([h, w]).Broadcast(0, c)));
        Tensor o = new(x.Shape, DType.F32);
        backend.Mul(o, x, gates);
        return o;
    }

    /// <summary>Upstream <c>image2patches</c> with <c>'b c (hg h) (wg w) -> b (c hg wg) h w'</c>: splits a
    /// <c>[1,3,H,W]</c> image into a <c>grid×grid</c> lattice of tiles stacked on channels, channel index
    /// <c>c·grid² + i·grid + j</c>.</summary>
    public static Tensor Patchify(IBackend backend, Tensor image, int grid)
    {
        long c = image.Shape[1], th = image.Shape[2] / grid, tw = image.Shape[3] / grid;
        Tensor o = new(new TensorShape(1, c * grid * grid, th, tw), DType.F32);
        backend.CopyStrided(o, image, StridedCopySpec.Gather(StridedView.Of([c, grid, th, grid, tw]).Permute([0, 1, 3, 2, 4])));
        return o;
    }
}
