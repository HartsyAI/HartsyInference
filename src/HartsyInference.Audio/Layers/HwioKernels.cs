using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Converts TensorFlow, Flax and JAX convolution kernels (<c>[kH, kW, C_in, C_out]</c>, HWIO) to the layouts the
/// engine's 2-D convolutions take. Any float dtype in; owned F32 out.</summary>
internal static class HwioKernels
{
    /// <summary><c>[C_out, C_in, kH, kW]</c> for <c>IBackend.Conv2D</c>. Both are cross-correlations, so no flip.</summary>
    public static Tensor ToConv2d(Tensor hwio) => Convert(hwio, transposed: false);

    /// <summary><c>[C_in, C_out, kH, kW]</c> for <c>IBackend.ConvTranspose2d</c>, flipped in both spatial axes: a JAX
    /// transposed convolution correlates the dilated input with the kernel as stored, while the engine scatters each
    /// input through it.</summary>
    public static Tensor ToConvTranspose2d(Tensor hwio) => Convert(hwio, transposed: true);

    private static unsafe Tensor Convert(Tensor hwio, bool transposed)
    {
        ArgumentNullException.ThrowIfNull(hwio);
        if (hwio.Shape.Rank != 4)
            throw new ArgumentException($"An HWIO kernel is [kH, kW, C_in, C_out], not {hwio.Shape}.", nameof(hwio));
        int kh = (int)hwio.Shape[0], kw = (int)hwio.Shape[1], cin = (int)hwio.Shape[2], cout = (int)hwio.Shape[3];
        Tensor? cast = hwio.DType == DType.F32 ? null : hwio.CastTo(DType.F32);
        try
        {
            float* src = (float*)(cast ?? hwio).DataPointer;
            Tensor result = transposed
                ? new Tensor(new TensorShape(cin, cout, kh, kw), DType.F32)
                : new Tensor(new TensorShape(cout, cin, kh, kw), DType.F32);
            float* dst = (float*)result.DataPointer;
            for (int y = 0; y < kh; y++)
                for (int x = 0; x < kw; x++)
                    for (int i = 0; i < cin; i++)
                    {
                        float* row = src + (((long)y * kw + x) * cin + i) * cout;
                        for (int o = 0; o < cout; o++)
                        {
                            long at = transposed
                                ? (((long)i * cout + o) * kh + (kh - 1 - y)) * kw + (kw - 1 - x)
                                : (((long)o * cin + i) * kh + y) * kw + x;
                            dst[at] = row[o];
                        }
                    }
            return result;
        }
        finally
        {
            cast?.Dispose();
        }
    }
}
