using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Streaming numerical fixtures from PixRenderer 573aeb68.</summary>
public sealed class PixRendererTests
{
    [Fact]
    public void StandardGridMatchesPublisher()
    {
        CheckGrid(false, [1, 0.9130435f, 0.7333333f, 0.14285713f, 0], [22.5159, 64.3525, 107.5245, 125.0344], [40, 81, 122, 126]);
    }

    [Fact]
    public void FastGridMatchesPublisher()
    {
        CheckGrid(true, [1, 0.8461538f, 0.2f, 0], [35.0351, 100.0614, 124.1518], [59, 120, 126]);
    }

    [Theory]
    [InlineData(0, 127, 1.0000004768371582f)]
    [InlineData(1000, 0, 1f)]
    public void StationaryTimeMatchesFloat32Endpoint(float time, int index, float mass)
    {
        float[] weights = new float[128];
        PixRendererSchedule.Coefficients(time, time, weights);
        Assert.Equal(1, weights[index]);
        Assert.Equal(mass, weights.Sum());
    }

    [Fact]
    public void InvalidIntervalsFailBeforeProjection()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererSchedule.Coefficients(float.NaN, 0, new float[128]));
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererSchedule.Coefficients(500, 600, new float[128]));
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererSchedule.Coefficients(500, float.NaN, new float[128]));
        Assert.Throws<ArgumentException>(() => PixRendererSchedule.Coefficients(1000, 0, new float[127]));
    }

    [Theory]
    [InlineData(false, 0, 22.5159f)]
    [InlineData(false, 3, 125.0344f)]
    [InlineData(true, 1, 100.0614f)]
    public void VelocityCombinesBasisWeightsBiasesAndFrameModulation(bool fast, int step, float moment)
    {
        using CpuBackend backend = new();
        using Tensor basis = new(new TensorShape(128 * 8, 2), DType.F32);
        using Tensor bias = new(new TensorShape(128 * 8), DType.F32);
        using Tensor modulation = new(new TensorShape(1, 2, 2), DType.F32);
        using Tensor hidden = new(new TensorShape(2, 2), DType.F32);
        using Tensor embedding = new(new TensorShape(2, 2), DType.F32);
        hidden.AsSpan<float>().Clear();
        modulation.AsSpan<float>().Clear();
        embedding.AsSpan<float>().Clear();
        embedding.AsSpan<float>()[2] = 1;
        basis.AsSpan<float>().Clear();
        for (int i = 0; i < 128 * 8; i++)
        {
            basis.AsSpan<float>()[i * 2] = i / 8;
            bias.AsSpan<float>()[i] = i % 8;
        }
        using PixRendererIntervalHead head = new(backend, basis, bias, modulation, fast);
        using Tensor result = head.Velocity(backend, hidden, embedding, step, 1, 1);
        Assert.Equal(new TensorShape([1, 2, 2, 2, 2]), result.Shape);
        for (int i = 0; i < 16; i++)
        {
            float expected = (i % 4) * 2 + i / 8 + (i % 8 < 4 ? 0 : moment);
            Assert.InRange(Math.Abs(result.AsSpan<float>()[i] - expected), 0, 0.0001f);
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => head.Velocity(backend, hidden, embedding, -1, 1, 1));
        Assert.Throws<ArgumentException>(() => head.Velocity(backend, hidden, embedding, step, 2, 1));
    }

    private static void CheckGrid(bool fast, float[] expected, double[] moments, int[] peaks)
    {
        float[] grid = PixRendererSchedule.Times(fast);
        Assert.Equal(expected, grid);
        float[] weights = new float[128];
        for (int i = 0; i < moments.Length; i++)
        {
            PixRendererSchedule.Coefficients((float)(grid[i] * 1000.0), (float)(grid[i + 1] * 1000.0), weights);
            Assert.All(weights, x => Assert.InRange(x, 0, 1));
            Assert.InRange(weights.Sum(x => (double)x), 0.9999999, 1.0000001);
            Assert.Equal(peaks[i], Array.IndexOf(weights, weights.Max()));
            double moment = weights.Select((x, index) => index * (double)x).Sum();
            Assert.InRange(Math.Abs(moment - moments[i]), 0, 0.00007);
        }
    }
}
