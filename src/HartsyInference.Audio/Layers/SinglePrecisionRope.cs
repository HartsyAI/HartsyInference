using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Half-split rotary tables for one position, <c>[1, headDim]</c> with entries <c>i</c> and <c>i + half</c> equal, with
/// the angle formed in single precision, <c>position / wavelength^(2i/headDim)</c>, as JAX and MLX models form it.</summary>
/// <remarks>The shared double-precision builder (<c>RopeFrequencyBuilder</c>) is not used: in streaming the position grows
/// without bound, and at thousands of steps a double-precision angle already differs from the one the model was trained
/// with.</remarks>
internal static class SinglePrecisionRope
{
    /// <summary>The cosine and sine tables of <paramref name="position"/>; the caller disposes them.</summary>
    public static (Tensor Cos, Tensor Sin) At(int headDim, int position, float wavelength)
    {
        int half = headDim / 2;
        Tensor cos = new(new TensorShape(1, headDim), DType.F32);
        Tensor? sin = null;
        try
        {
            sin = new Tensor(new TensorShape(1, headDim), DType.F32);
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
        catch
        {
            cos.Dispose();
            sin?.Dispose();
            throw;
        }
    }
}
