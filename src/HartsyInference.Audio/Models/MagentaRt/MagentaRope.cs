using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>Half-split rotary tables for one position, <c>[1, headDim]</c> with entry <c>i</c> and <c>i + half</c> equal.</summary>
/// <remarks>The angle is formed in single precision, <c>position / wavelength^(2i/headDim)</c>, as upstream forms it: the
/// position grows without bound in streaming, and at thousands of frames a double-precision angle already differs from
/// the one the model was trained with.</remarks>
internal static class MagentaRope
{
    public static (Tensor Cos, Tensor Sin) At(int headDim, int position, float wavelength)
    {
        int half = headDim / 2;
        Tensor cos = new(new TensorShape(1, headDim), DType.F32);
        Tensor sin = new(new TensorShape(1, headDim), DType.F32);
        Span<float> c = cos.AsSpan<float>();
        Span<float> s = sin.AsSpan<float>();
        for (int i = 0; i < half; i++)
        {
            float timescale = MathF.Pow(wavelength, 2f * i / headDim);
            float radians = position / timescale;
            c[i] = c[i + half] = (float)Math.Cos(radians);
            s[i] = s[i + half] = (float)Math.Sin(radians);
        }
        return (cos, sin);
    }
}
