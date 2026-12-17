using HartsyInference.Audio.Watermark.SilentCipher;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Watermark;

/// <summary>One SilentCipher layer against a plain loop implementation of <c>BatchNorm2d(conv(x) · sigmoid(gate(x)))</c> with the batch statistics of its own input.</summary>
public sealed class SilentCipherLayerTests
{
    private const int InC = 3, OutC = 4, H = 6, W = 11;

    private static Dictionary<string, Tensor> Weights(int k, Random rng)
    {
        Tensor T(long[] shape, float lo, float hi)
        {
            Tensor t = new(new TensorShape(shape), DType.F32);
            Span<float> d = t.AsSpan<float>();
            for (int i = 0; i < d.Length; i++) d[i] = lo + (hi - lo) * (float)rng.NextDouble();
            return t;
        }

        return new Dictionary<string, Tensor>
        {
            ["m.conv.weight"] = T([OutC, InC, k, k], -0.6f, 0.6f),
            ["m.conv.bias"] = T([OutC], -0.3f, 0.3f),
            ["m.gate.weight"] = T([OutC, InC, k, k], -0.6f, 0.6f),
            ["m.gate.bias"] = T([OutC], -0.3f, 0.3f),
            ["m.bn.weight"] = T([OutC], 0.5f, 1.5f),
            ["m.bn.bias"] = T([OutC], -0.4f, 0.4f),
            // The stored running statistics are not used; values far from the batch's make a layer that used them fail.
            ["m.bn.running_mean"] = T([OutC], 5f, 6f),
            ["m.bn.running_var"] = T([OutC], 40f, 50f),
        };
    }

    private static float[] Reference(Dictionary<string, Tensor> w, float[] x, int k)
    {
        float[] cw = w["m.conv.weight"].AsReadOnlySpan<float>().ToArray(), cb = w["m.conv.bias"].AsReadOnlySpan<float>().ToArray();
        float[] gw = w["m.gate.weight"].AsReadOnlySpan<float>().ToArray(), gb = w["m.gate.bias"].AsReadOnlySpan<float>().ToArray();
        float[] gamma = w["m.bn.weight"].AsReadOnlySpan<float>().ToArray(), beta = w["m.bn.bias"].AsReadOnlySpan<float>().ToArray();
        int pad = k / 2;
        double[] y = new double[OutC * H * W];
        for (int o = 0; o < OutC; o++)
            for (int r = 0; r < H; r++)
                for (int c = 0; c < W; c++)
                {
                    double conv = cb[o], gate = gb[o];
                    for (int i = 0; i < InC; i++)
                        for (int dr = 0; dr < k; dr++)
                            for (int dc = 0; dc < k; dc++)
                            {
                                int rr = r + dr - pad, cc = c + dc - pad;
                                if (rr < 0 || rr >= H || cc < 0 || cc >= W) continue;
                                double v = x[(i * H + rr) * W + cc];
                                conv += cw[((o * InC + i) * k + dr) * k + dc] * v;
                                gate += gw[((o * InC + i) * k + dr) * k + dc] * v;
                            }

                    y[(o * H + r) * W + c] = conv / (1 + Math.Exp(-gate));
                }

        float[] result = new float[y.Length];
        for (int o = 0; o < OutC; o++)
        {
            double mean = 0;
            for (int i = 0; i < H * W; i++) mean += y[o * H * W + i];
            mean /= H * W;
            double var = 0;
            for (int i = 0; i < H * W; i++) var += (y[o * H * W + i] - mean) * (y[o * H * W + i] - mean);
            var /= H * W;
            for (int i = 0; i < H * W; i++) result[o * H * W + i] = (float)((y[o * H * W + i] - mean) / Math.Sqrt(var + 1e-5) * gamma[o] + beta[o]);
        }

        return result;
    }

    [Theory]
    [InlineData(3, 1000)]
    [InlineData(3, 1)]
    [InlineData(3, 4)]
    [InlineData(1, 3)]
    public void Forward_IsTheGatedConvolution_NormalisedWithItsOwnBatchStatistics(int k, int tileColumns)
    {
        Random rng = new(11);
        Dictionary<string, Tensor> w = Weights(k, rng);
        float[] x = new float[InC * H * W];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4 - 1);
        SilentCipherLayer layer = SilentCipherLayer.Load(w, "m");

        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(1, InC, H, W), DType.F32);
        x.CopyTo(input.AsSpan<float>());
        using Tensor output = layer.Forward(backend, input, tileColumns);

        float[] expected = Reference(w, x, k);
        ReadOnlySpan<float> got = output.AsReadOnlySpan<float>();
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(got[i] - expected[i]) <= 2e-5f * (1f + MathF.Abs(expected[i])), $"element {i}: {got[i]} vs {expected[i]}");

        // Each channel leaves with the mean β and variance γ² (up to ε): the batch statistics, not the stored ones.
        float[] beta = w["m.bn.bias"].AsReadOnlySpan<float>().ToArray();
        for (int o = 0; o < OutC; o++)
        {
            double mean = 0;
            for (int i = 0; i < H * W; i++) mean += got[o * H * W + i];
            Assert.Equal(beta[o], mean / (H * W), 3);
        }
    }

    [Fact]
    public void Forward_DependsOnTheWholeClip()
    {
        // The same frames normalised alone and next to a louder passage come out differently: the statistics are the clip's.
        Random rng = new(5);
        Dictionary<string, Tensor> w = Weights(3, rng);
        SilentCipherLayer layer = SilentCipherLayer.Load(w, "m");
        using CpuBackend backend = new();
        float[] x = new float[InC * H * W];
        for (int i = 0; i < x.Length; i++) x[i] = (float)rng.NextDouble();
        float[] loud = (float[])x.Clone();
        for (int i = 0; i < loud.Length; i++)
            if (i % W >= W / 2) loud[i] *= 20f;

        using Tensor a = new(new TensorShape(1, InC, H, W), DType.F32);
        using Tensor b = new(new TensorShape(1, InC, H, W), DType.F32);
        x.CopyTo(a.AsSpan<float>());
        loud.CopyTo(b.AsSpan<float>());
        using Tensor ya = layer.Forward(backend, a, 1000);
        using Tensor yb = layer.Forward(backend, b, 1000);
        Assert.True(MathF.Abs(ya.AsReadOnlySpan<float>()[0] - yb.AsReadOnlySpan<float>()[0]) > 1e-3f);
    }
}
