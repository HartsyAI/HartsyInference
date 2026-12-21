using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class CpuVarianceTests
{
    [Theory]
    [InlineData(true, 7, 10000f, 0.25f)]
    [InlineData(false, 7, 10000f, 0.25f)]
    [InlineData(true, 8, -10000f, 0.25f)]
    [InlineData(false, 8, -10000f, 0.25f)]
    [InlineData(true, 17, 1e20f, 1e15f)]
    [InlineData(false, 17, 1e20f, 1e15f)]
    [InlineData(true, 33, 1e20f, 0f)]
    [InlineData(false, 33, 1e20f, 0f)]
    public void OffsetRowsMatchCenteredPopulationVariance(bool grouped, int width, float offset, float step)
    {
        const int channels = 4;
        const float eps = 1e-5f;
        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(2, channels, width), DType.F32);
        TensorShape affine = new(grouped ? channels : width);
        using Tensor weight = new(affine, DType.F32);
        using Tensor bias = new(affine, DType.F32);
        Span<float> x = input.AsSpan<float>();
        Span<float> w = weight.AsSpan<float>();
        Span<float> b = bias.AsSpan<float>();
        for (int i = 0; i < x.Length; i++) x[i] = offset + i % 4 * step;
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = (1 + i % 3) / 2f;
            b[i] = i * 0.125f;
        }
        float[] original = x.ToArray();

        if (grouped) backend.GroupNorm(input, input, weight, bias, 2, eps);
        else backend.LayerNorm(input, input, weight, bias, eps);

        int count = grouped ? 2 * width : width;
        for (int start = 0; start < x.Length; start += count)
        {
            double mean = 0, sum = 0;
            for (int j = 0; j < count; j++)
            {
                double delta = original[start + j] - mean;
                mean += delta / (j + 1);
                sum += delta * (original[start + j] - mean);
            }
            for (int i = start; i < start + count; i++)
            {
                int at = grouped ? i / width % channels : i % width;
                double expected = (original[i] - mean) / Math.Sqrt(sum / count + eps) * w[at] + b[at];
                Assert.InRange(Math.Abs(x[i] - expected), 0, 1e-6);
            }
        }
    }
}
