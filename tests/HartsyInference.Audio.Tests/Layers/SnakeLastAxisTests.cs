using HartsyInference.Audio.Layers;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Layers;

/// <summary>Snake with its parameters on the last axis, against the formula, for a checkpoint that stores the inverse of beta.</summary>
public sealed class SnakeLastAxisTests
{
    [Fact]
    public void EveryElementUsesItsOwnParameters()
    {
        using CpuBackend cpu = new();
        using Tensor x = new(new TensorShape(1, 2, 3, 4), DType.F32);
        using Tensor alpha = new(new TensorShape(4), DType.F32), inverse = new(new TensorShape(4), DType.F32);
        for (int i = 0; i < 24; i++) x.AsSpan<float>()[i] = (i - 11) * 0.37f;
        for (int i = 0; i < 4; i++) (alpha.AsSpan<float>()[i], inverse.AsSpan<float>()[i]) = (0.5f + i, 2f / (i + 1));
        float[] before = x.AsReadOnlySpan<float>().ToArray();
        using Tensor beta = SnakeLastAxis.BetaFromInverse(inverse);
        using Tensor result = SnakeLastAxis.Apply(cpu, x, alpha, beta);
        Assert.Equal(x.Shape, result.Shape);
        Assert.Equal(before, x.AsReadOnlySpan<float>().ToArray());
        for (int i = 0; i < 24; i++)
        {
            double want = before[i] + Math.Pow(Math.Sin((0.5 + i % 4) * before[i]), 2) * (2.0 / (i % 4 + 1));
            Assert.Equal(want, result.AsReadOnlySpan<float>()[i], 1e-5);
        }
        using Tensor consumed = SnakeLastAxis.Consume(cpu, x, alpha, beta);
        Assert.Equal(result.AsReadOnlySpan<float>().ToArray(), consumed.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void OperandsThatDoNotFit_AreRefusedAndKeepTheirBuffers()
    {
        using CpuBackend cpu = new();
        using Tensor x = new(new TensorShape(2, 4), DType.F32), four = new(new TensorShape(4), DType.F32);
        using Tensor three = new(new TensorShape(3), DType.F32), half = new(new TensorShape(4), DType.BF16);
        Assert.Throws<ArgumentException>(() => SnakeLastAxis.Consume(cpu, x, three, four));
        Assert.Throws<ArgumentException>(() => SnakeLastAxis.Consume(cpu, x, four, three));
        Assert.Throws<NotSupportedException>(() => SnakeLastAxis.Apply(cpu, x, half, four));
        Assert.Throws<NotSupportedException>(() => SnakeLastAxis.BetaFromInverse(half));
        Assert.Equal(8, x.AsReadOnlySpan<float>().Length);
    }
}
