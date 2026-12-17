using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>CUDA <see cref="IBackend.LinearWeightRows"/> on a dense BF16 or F16 weight at decode sizes, against the same rows of the
/// full <see cref="IBackend.Linear"/> and against a double-precision product of the F32 activation. A range used to take the 16-bit
/// GEMM, which rounds the activation to the weight's dtype, while the full product took the F32-activation GEMV, so a window of
/// logits was about 1e-3 of its size away from the same rows of the full logits.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudaDenseRowRangeGemvTests(ITestOutputHelper log)
{
    private const int Rows = 96, Columns = 72, Offset = 40, Count = 24;

    // F32 accumulation over 72 products of the stored weight values: rounding only, far below the activation's 16-bit rounding.
    private const double ExactRelative = 1e-5;

    /// <summary>BF16 and F16, one token and a few (the GEMV's row-reuse path), with and without a bias.</summary>
    [CudaDeviceFact]
    public void ARowRangeEqualsThoseRowsOfTheFullProduct()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        Check(cuda, DType.BF16, 1, true);
        Check(cuda, DType.BF16, 1, false);
        Check(cuda, DType.BF16, 3, true);
        Check(cuda, DType.F16, 1, true);
        Check(cuda, DType.F16, 4, false);
    }

    private void Check(IBackend cuda, DType dtype, int tokens, bool withBias)
    {
        Random random = new(17);
        float[] weightValues = Values(random, Rows * Columns);
        float[] inputValues = Values(random, tokens * Columns);
        float[] biasValues = Values(random, Rows);
        using Tensor weight = new(new TensorShape(Rows, Columns), dtype);
        Span<ushort> stored = weight.AsSpan<ushort>();
        for (int i = 0; i < weightValues.Length; i++)
        {
            stored[i] = dtype == DType.BF16 ? TensorCasts.F32ToBf16Bits(weightValues[i])
                : BitConverter.HalfToUInt16Bits((Half)weightValues[i]);
            weightValues[i] = dtype == DType.BF16 ? BitConverter.UInt32BitsToSingle((uint)stored[i] << 16) : (float)BitConverter.UInt16BitsToHalf(stored[i]);
        }
        using Tensor input = new(new TensorShape(tokens, Columns), DType.F32);
        inputValues.CopyTo(input.AsSpan<float>());
        using Tensor bias = new(new TensorShape(Rows), DType.F32);
        biasValues.CopyTo(bias.AsSpan<float>());
        Tensor? biasOrNull = withBias ? bias : null;

        using Tensor full = new(new TensorShape(tokens, Rows), DType.F32);
        cuda.Linear(full, input, weight, biasOrNull);
        using Tensor range = new(new TensorShape(tokens, Count), DType.F32);
        cuda.LinearWeightRows(range, input, weight, biasOrNull, Offset, Count);
        cuda.Sync();

        ReadOnlySpan<float> f = full.AsReadOnlySpan<float>();
        ReadOnlySpan<float> r = range.AsReadOnlySpan<float>();
        double againstFull = 0, againstExact = 0;
        for (int t = 0; t < tokens; t++)
        {
            for (int j = 0; j < Count; j++)
            {
                int row = Offset + j;
                double exact = withBias ? biasValues[row] : 0;
                for (int c = 0; c < Columns; c++)
                    exact += (double)weightValues[(row * Columns) + c] * inputValues[(t * Columns) + c];
                float got = r[(t * Count) + j];
                againstFull = Math.Max(againstFull, Math.Abs(got - f[(t * Rows) + row]));
                againstExact = Math.Max(againstExact, Math.Abs(got - exact) / Math.Max(1.0, Math.Abs(exact)));
            }
        }
        log.WriteLine($"{dtype} m={tokens} bias={withBias}: range against full {againstFull:E2}, against exact {againstExact:E2} relative");
        Assert.Equal(0.0, againstFull);
        Assert.True(againstExact < ExactRelative, $"range against the exact product {againstExact:E2}");
    }

    private static float[] Values(Random random, int count)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)((random.NextDouble() * 2) - 1);
        return values;
    }
}
