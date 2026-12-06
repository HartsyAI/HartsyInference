using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>Helpers shared by the SSM delta-prefill GPU parity tests.</summary>
internal static class SsmTestSupport
{
    public const float DefaultTol = 1e-4f;

    public static Tensor Make(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    public static Tensor Make(Random rng, int n, float lo, float hi, params long[] shape)
        => Make(Floats(rng, n, lo, hi), shape);

    public static float[] Floats(Random rng, int n, float lo, float hi)
    {
        float[] values = new float[n];
        for (int i = 0; i < n; i++) values[i] = lo + (float)rng.NextDouble() * (hi - lo);
        return values;
    }

    public static void AssertClose(ReadOnlySpan<float> want, ReadOnlySpan<float> got, string what, float tol = DefaultTol)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.True(MathF.Abs(want[i] - got[i]) <= tol, $"{what}[{i}] want {want[i]} got {got[i]}");
    }

    /// <summary>Scales each contiguous row of <paramref name="x"/> to unit L2 norm, as the model's q and k are per key head.</summary>
    public static void L2NormRows(float[] x, int rowLen, float eps)
    {
        for (int r = 0; r < x.Length / rowLen; r++)
        {
            float sumSq = 0f;
            for (int c = 0; c < rowLen; c++) sumSq += x[r * rowLen + c] * x[r * rowLen + c];
            float inv = 1f / MathF.Sqrt(sumSq + eps);
            for (int c = 0; c < rowLen; c++) x[r * rowLen + c] *= inv;
        }
    }
}
