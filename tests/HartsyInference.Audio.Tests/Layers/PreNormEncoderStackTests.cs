using HartsyInference.Audio.Layers;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Layers;

/// <summary>The pre-norm encoder stack on small random weights against a plain double-precision implementation of its formulas.</summary>
[Trait("Category", "Unit")]
public sealed unsafe class PreNormEncoderStackTests
{
    private const int Dim = 8;
    private const int Heads = 2;
    private const int Ffn = 12;
    private const int Tokens = 5;
    private const float Eps = 1e-5f;

    [Fact]
    public void Forward_MatchesTheFormulas_AtEveryDepth()
    {
        Random random = new(7);
        List<Tensor> owned = [];
        PreNormBlockWeights[] blocks = [.. Enumerable.Range(0, 2).Select(_ => Block(random, owned))];
        Tensor finalNorm = Random1d(random, Dim, owned);
        float[] input = Values(random, Tokens * Dim, 1.0);
        using Tensor x = Host(input);
        using PreNormEncoderStack stack = new(Dim, Heads, Ffn, Eps, blocks, finalNorm);
        IBackend backend = new CpuBackend();

        double[] expected = ToDouble(input);
        for (int depth = 0; depth <= 2; depth++)
        {
            using Tensor got = stack.ForwardBlocks(backend, x, depth);
            double[] want = expected;
            Assert.True(MaxAbsDiff(got, want) < 1e-5, $"{depth} blocks differ by {MaxAbsDiff(got, want)}");
            if (depth < 2)
            {
                expected = Block(expected, blocks[depth]);
            }
        }
        using Tensor full = stack.Forward(backend, x);
        double[] normed = RmsNorm(expected, finalNorm);
        Assert.True(MaxAbsDiff(full, normed) < 1e-5, $"the stack differs by {MaxAbsDiff(full, normed)}");
        foreach (Tensor t in owned)
        {
            t.Dispose();
        }
    }

    [Fact]
    public void Forward_RefusesAnInputOfAnotherWidth_AndMoreBlocksThanItHas()
    {
        Random random = new(3);
        List<Tensor> owned = [];
        using PreNormEncoderStack stack = new(Dim, Heads, Ffn, Eps, [Block(random, owned)], Random1d(random, Dim, owned));
        IBackend backend = new CpuBackend();
        using Tensor wrong = new(new TensorShape(1, 3, Dim + 1), DType.F32);
        Assert.Throws<ArgumentException>(() => stack.Forward(backend, wrong));
        using Tensor x = new(new TensorShape(1, 3, Dim), DType.F32);
        Assert.Throws<ArgumentOutOfRangeException>(() => stack.ForwardBlocks(backend, x, 2));
        Assert.Throws<ArgumentException>(() => new PreNormEncoderStack(Dim, 3, Ffn, Eps, [], Random1d(random, Dim, owned)));
    }

    private static double[] Block(double[] x, PreNormBlockWeights w)
    {
        double[] n1 = RmsNorm(x, w.AttentionNorm);
        double[] q = Linear(n1, w.Query, Dim, Dim), k = Linear(n1, w.Key, Dim, Dim), v = Linear(n1, w.Value, Dim, Dim);
        int headDim = Dim / Heads;
        double[] context = new double[Tokens * Dim];
        for (int h = 0; h < Heads; h++)
        {
            for (int i = 0; i < Tokens; i++)
            {
                double[] score = new double[Tokens];
                for (int j = 0; j < Tokens; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < headDim; d++)
                    {
                        dot += q[(i * Dim) + (h * headDim) + d] * k[(j * Dim) + (h * headDim) + d];
                    }
                    score[j] = dot / Math.Sqrt(headDim);
                }
                double max = score.Max();
                double sum = score.Sum(s => Math.Exp(s - max));
                for (int j = 0; j < Tokens; j++)
                {
                    double p = Math.Exp(score[j] - max) / sum;
                    for (int d = 0; d < headDim; d++)
                    {
                        context[(i * Dim) + (h * headDim) + d] += p * v[(j * Dim) + (h * headDim) + d];
                    }
                }
            }
        }
        double[] attended = Linear(context, w.Output, Dim, Dim);
        double[] hidden = x.Zip(attended, (a, b) => a + b).ToArray();
        double[] n2 = RmsNorm(hidden, w.FeedForwardNorm);
        double[] gate = Linear(n2, w.Gate, Dim, Ffn), up = Linear(n2, w.Up, Dim, Ffn);
        double[] act = gate.Zip(up, (g, u) => g / (1 + Math.Exp(-g)) * u).ToArray();
        double[] down = Linear(act, w.Down, Ffn, Dim);
        return hidden.Zip(down, (a, b) => a + b).ToArray();
    }

    private static double[] RmsNorm(double[] x, Tensor weight)
    {
        double[] w = ToDouble(new ReadOnlySpan<float>((void*)weight.DataPointer, Dim).ToArray());
        double[] result = new double[x.Length];
        for (int t = 0; t < x.Length / Dim; t++)
        {
            double ms = 0;
            for (int d = 0; d < Dim; d++)
            {
                ms += x[(t * Dim) + d] * x[(t * Dim) + d];
            }
            double scale = 1.0 / Math.Sqrt((ms / Dim) + Eps);
            for (int d = 0; d < Dim; d++)
            {
                result[(t * Dim) + d] = x[(t * Dim) + d] * scale * w[d];
            }
        }
        return result;
    }

    private static double[] Linear(double[] x, Tensor weight, int inDim, int outDim)
    {
        ReadOnlySpan<float> w = new((void*)weight.DataPointer, inDim * outDim);
        int rows = x.Length / inDim;
        double[] result = new double[rows * outDim];
        for (int r = 0; r < rows; r++)
        {
            for (int o = 0; o < outDim; o++)
            {
                double sum = 0;
                for (int i = 0; i < inDim; i++)
                {
                    sum += x[(r * inDim) + i] * w[(o * inDim) + i];
                }
                result[(r * outDim) + o] = sum;
            }
        }
        return result;
    }

    private static PreNormBlockWeights Block(Random random, List<Tensor> owned) => new(
        Random1d(random, Dim, owned), Matrix(random, Dim, Dim, owned), Matrix(random, Dim, Dim, owned), Matrix(random, Dim, Dim, owned), Matrix(random, Dim, Dim, owned),
        Random1d(random, Dim, owned), Matrix(random, Ffn, Dim, owned), Matrix(random, Ffn, Dim, owned), Matrix(random, Dim, Ffn, owned));

    private static Tensor Random1d(Random random, int n, List<Tensor> owned)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        float[] values = Values(random, n, 0.5);
        for (int i = 0; i < n; i++)
        {
            values[i] += 1f;
        }
        values.CopyTo(new Span<float>((void*)t.DataPointer, n));
        owned.Add(t);
        return t;
    }

    private static Tensor Matrix(Random random, int rows, int cols, List<Tensor> owned)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        Values(random, rows * cols, 0.5).CopyTo(new Span<float>((void*)t.DataPointer, rows * cols));
        owned.Add(t);
        return t;
    }

    private static float[] Values(Random random, int n, double scale)
    {
        float[] values = new float[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = (float)((random.NextDouble() - 0.5) * 2 * scale);
        }
        return values;
    }

    private static Tensor Host(float[] values)
    {
        Tensor t = new(new TensorShape(1, Tokens, Dim), DType.F32);
        values.CopyTo(new Span<float>((void*)t.DataPointer, values.Length));
        return t;
    }

    private static double[] ToDouble(float[] values) => [.. values.Select(v => (double)v)];

    private static double MaxAbsDiff(Tensor got, double[] want)
    {
        ReadOnlySpan<float> g = new((void*)got.DataPointer, (int)got.ElementCount);
        Assert.Equal(want.Length, g.Length);
        double worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(g[i] - want[i]));
        }
        return worst;
    }
}
