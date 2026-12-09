using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

/// <summary>The per-head LayerNorm option of the attention layer's Q/K norm (weight and bias, as Depth Anything 3 uses): normalised over each head's dims, with the layer's own epsilon.</summary>
public sealed class AttentionQkLayerNormTests
{
    private const int Tokens = 3, Heads = 2, HeadDim = 4;

    [Fact]
    public void PerHeadLayerNorm_NormalisesEachHeadWithWeightAndBias()
    {
        float[] q = [.. Enumerable.Range(0, Tokens * Heads * HeadDim).Select(i => MathF.Sin(i * 1.7f) * 2f + 0.3f)];
        float[] k = [.. Enumerable.Range(0, Tokens * Heads * HeadDim).Select(i => MathF.Cos(i * 0.9f) - 0.4f)];
        float[] qw = [1.5f, 0.5f, 1f, 2f], qb = [0.1f, -0.2f, 0f, 0.3f], kw = [1f, 1f, 0.5f, 2f], kb = [0f, 0.1f, 0.2f, -0.3f];
        AttentionLayer layer = new(
            new AttentionLayerConfig { Heads = Heads, KvHeads = Heads, HeadDim = HeadDim, QkNorm = AttentionQkNorm.PerHeadLayerNorm },
            new AttentionNormWeights(Tensor1(qw), Tensor1(kw), 1e-5f, 1e-5f, Tensor1(qb), Tensor1(kb)));
        Tensor queries = Heads4(q), keys = Heads4(k);
        using CpuBackend backend = new();

        layer.NormalizeQk(backend, ref queries, ref keys);

        float[] expectedQ = Expected(q, qw, qb), expectedK = Expected(k, kw, kb);
        for (int i = 0; i < expectedQ.Length; i++)
        {
            Assert.Equal(expectedQ[i], queries.AsReadOnlySpan<float>()[i], 4);
            Assert.Equal(expectedK[i], keys.AsReadOnlySpan<float>()[i], 4);
        }
        queries.Dispose();
        keys.Dispose();
    }

    [Fact]
    public void PerHeadLayerNorm_NeedsTheBiasesInTheWeights()
    {
        AttentionLayerConfig config = new() { Heads = Heads, KvHeads = Heads, HeadDim = HeadDim, QkNorm = AttentionQkNorm.PerHeadLayerNorm };
        using Tensor projection = new(new TensorShape(Heads * HeadDim, Heads * HeadDim), DType.F32);
        using Tensor norm = Tensor1([1f, 1f, 1f, 1f]);

        Assert.Throws<ArgumentException>(() => new AttentionLayer(config, new AttentionLayerWeights
        {
            Query = projection, Key = projection, Value = projection, Output = projection, QueryNorm = norm, KeyNorm = norm,
        }));
    }

    [Theory]
    [InlineData(AttentionQkNorm.PerHeadLayerNorm, false)]
    [InlineData(AttentionQkNorm.PerHead, true)]
    public void TheNormFollowsTheConfig_AndABiasMismatchIsRefused(AttentionQkNorm kind, bool withBias)
    {
        using Tensor weight = Tensor1([1f, 1f, 1f, 1f]), bias = Tensor1([0f, 0f, 0f, 0f]);
        AttentionLayerConfig config = new() { Heads = Heads, KvHeads = Heads, HeadDim = HeadDim, QkNorm = kind };

        Assert.Throws<ArgumentException>(() => new AttentionLayer(config, new AttentionNormWeights(weight, weight, 1e-5f, 1e-5f, withBias ? bias : null, withBias ? bias : null)));
    }

    private static Tensor Tensor1(float[] values)
    {
        Tensor tensor = new(new TensorShape(values.Length), DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static Tensor Heads4(float[] values)
    {
        Tensor tensor = new(new TensorShape(1, Tokens, Heads, HeadDim), DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static float[] Expected(float[] values, float[] weight, float[] bias)
    {
        float[] result = new float[values.Length];
        for (int row = 0; row < values.Length / HeadDim; row++)
        {
            double mean = 0, variance = 0;
            for (int d = 0; d < HeadDim; d++) mean += values[row * HeadDim + d] / HeadDim;
            for (int d = 0; d < HeadDim; d++) variance += Math.Pow(values[row * HeadDim + d] - mean, 2) / HeadDim;
            for (int d = 0; d < HeadDim; d++) result[row * HeadDim + d] = (float)((values[row * HeadDim + d] - mean) / Math.Sqrt(variance + 1e-5) * weight[d] + bias[d]);
        }
        return result;
    }
}
