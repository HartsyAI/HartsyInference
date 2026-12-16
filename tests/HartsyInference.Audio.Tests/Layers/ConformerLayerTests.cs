using HartsyInference.Audio.Layers.Conformer;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Layers;

/// <summary>The shared Conformer layer against a plain-loop reference, in the variant a speech-recognition encoder uses (RMS norms, SwiGLU,
/// query and key norms, batch norm folded into the depthwise convolution) and in the LayerNorm/GELU variant. Synthetic weights, no downloads.</summary>
public sealed class ConformerLayerTests
{
    private const int Tokens = 11, Dim = 32, Heads = 4, HeadDim = 8, Inner = 48, Kernel = 5;
    private const float BatchNormEps = 1e-5f;

    private readonly Random _random = new(7);

    [Fact]
    public void RmsSwiGluQkNormFoldedBatchNorm_MatchesThePlainLoopReference()
    {
        ConformerLayerConfig config = Config(ConformerNormKind.RmsNorm, ConformerFeedForwardKind.Gated, ConformerConvNormKind.FoldedBatchNorm,
            qkNorm: true, convBias: true, finalNorm: false);
        Fixture fixture = Fixture.Build(this, config);
        using Tensor input = Random2D(Tokens, Dim);
        float[] expected = Reference(fixture, config, ToArray(input));
        Assert.True(Close(expected, Run(fixture.Layer(config), config, input), 2e-4f));
    }

    [Fact]
    public void LayerNormGeluClosingNorm_MatchesThePlainLoopReference()
    {
        ConformerLayerConfig config = Config(ConformerNormKind.LayerNorm, ConformerFeedForwardKind.Plain, ConformerConvNormKind.LayerNorm,
            qkNorm: false, convBias: false, finalNorm: true);
        Fixture fixture = Fixture.Build(this, config);
        using Tensor input = Random2D(Tokens, Dim);
        float[] expected = Reference(fixture, config, ToArray(input));
        Assert.True(Close(expected, Run(fixture.Layer(config), config, input), 2e-4f));
    }

    [Fact]
    public void ABatchNormFoldedIntoTheDepthwiseConvolution_EqualsTheConvolutionThenTheNorm()
    {
        using Tensor taps = Random3D(Dim, 1, Kernel);
        using Tensor bias = Random1D(Dim);
        using Tensor gamma = Positive1D(Dim);
        using Tensor beta = Random1D(Dim);
        using Tensor mean = Random1D(Dim);
        using Tensor variance = Positive1D(Dim);
        (Tensor foldedWeight, Tensor foldedBias) = ConformerWeightFolding.FoldBatchNorm(taps, bias, gamma, beta, mean, variance, BatchNormEps);
        using Tensor w = foldedWeight;
        using Tensor b = foldedBias;
        using Tensor input = Random3D(1, Dim, 9);
        using Tensor folded = new(new TensorShape(1, Dim, 9), DType.F32);
        using Tensor plain = new(new TensorShape(1, Dim, 9), DType.F32);
        IBackend backend = new CpuBackend();
        backend.Conv1d(folded, input, w, b, stride: 1, padLeft: 2, padRight: 2, dilation: 1, groups: Dim);
        backend.Conv1d(plain, input, taps, bias, stride: 1, padLeft: 2, padRight: 2, dilation: 1, groups: Dim);
        float[] expected = ToArray(plain);
        for (int c = 0; c < Dim; c++)
        {
            for (int t = 0; t < 9; t++)
            {
                float scale = ToArray(gamma)[c] / MathF.Sqrt(ToArray(variance)[c] + BatchNormEps);
                expected[c * 9 + t] = (expected[c * 9 + t] - ToArray(mean)[c]) * scale + ToArray(beta)[c];
            }
        }
        Assert.True(Close(expected, ToArray(folded), 1e-5f));
    }

    [Fact]
    public void AConfigThatNeedsAMissingTensor_IsRefusedByName()
    {
        ConformerLayerConfig config = Config(ConformerNormKind.RmsNorm, ConformerFeedForwardKind.Gated, ConformerConvNormKind.FoldedBatchNorm,
            qkNorm: true, convBias: true, finalNorm: false);
        Fixture fixture = Fixture.Build(this, config);
        ConformerLayerWeights withoutQkNorm = fixture.Weights with { QueryNormWeight = null };
        ArgumentException error = Assert.Throws<ArgumentException>(() => new ConformerLayer(config, withoutQkNorm));
        Assert.Contains("query and key norms", error.Message);
    }

    private ConformerLayerConfig Config(ConformerNormKind norm, ConformerFeedForwardKind feedForward, ConformerConvNormKind convNorm, bool qkNorm,
        bool convBias, bool finalNorm) => new()
    {
        Dim = Dim, Heads = Heads, HeadDim = HeadDim, Intermediate = Inner, ConvKernel = Kernel, Norm = norm, FeedForward = feedForward,
        ConvNorm = convNorm, QkNorm = qkNorm,
        FeedForwardActivation = feedForward == ConformerFeedForwardKind.Gated ? ConformerActivation.Silu : ConformerActivation.GeluErf,
        ConvActivation = convNorm == ConformerConvNormKind.FoldedBatchNorm ? ConformerActivation.Silu : ConformerActivation.GeluErf, ConvBias = convBias, FinalNorm = finalNorm, NormEps = 1e-5f, QkNormEps = 1e-6f,
        AttentionInputBias = norm == ConformerNormKind.LayerNorm, AttentionOutputBias = true,
        FeedForwardBias = true,
    };

    private float[] Run(ConformerLayer layer, ConformerLayerConfig config, Tensor input)
    {
        using ConformerScratch scratch = new(config, Tokens);
        using Tensor output = new(new TensorShape(Tokens, Dim), DType.F32);
        layer.Forward(new CpuBackend(), input, output, scratch);
        return ToArray(output);
    }

    private static bool Close(float[] expected, float[] actual, float tolerance)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            if (!float.IsFinite(actual[i]) || MathF.Abs(expected[i] - actual[i]) > tolerance * (1f + MathF.Abs(expected[i])))
            {
                return false;
            }
        }
        return true;
    }

    private static unsafe float[] ToArray(Tensor tensor)
    {
        float[] values = new float[tensor.Shape.ElementCount];
        new ReadOnlySpan<float>(tensor.DataPointer, values.Length).CopyTo(values);
        return values;
    }

    private unsafe Tensor Fill(Tensor tensor, float scale, float offset)
    {
        float* p = (float*)tensor.DataPointer;
        for (long i = 0; i < tensor.Shape.ElementCount; i++)
        {
            p[i] = (float)(_random.NextDouble() - 0.5) * scale + offset;
        }
        return tensor;
    }

    private Tensor Random1D(int n) => Fill(new Tensor(new TensorShape(n), DType.F32), 0.5f, 0f);

    private Tensor Positive1D(int n) => Fill(new Tensor(new TensorShape(n), DType.F32), 0.5f, 1f);

    private Tensor Random2D(int a, int b) => Fill(new Tensor(new TensorShape(a, b), DType.F32), 0.5f, 0f);

    private Tensor Random3D(int a, int b, int c) => Fill(new Tensor(new TensorShape(a, b, c), DType.F32), 0.5f, 0f);

    private static float[] Reference(Fixture f, ConformerLayerConfig c, float[] x)
    {
        float[] h = x;
        h = Residual(h, FeedForward(f.W.FeedForward1, c, h), c.FeedForwardScale);
        h = Residual(h, Attention(f.W, c, h), 1f);
        h = Residual(h, Convolution(f, c, h), 1f);
        h = Residual(h, FeedForward(f.W.FeedForward2, c, h), c.FeedForwardScale);
        return c.FinalNorm ? LayerNorm(h, ToArray(f.W.FinalNormWeight!), ToArray(f.W.FinalNormBias!), c.NormEps) : h;
    }

    private static float[] Residual(float[] a, float[] b, float scale)
    {
        float[] r = new float[a.Length];
        for (int i = 0; i < r.Length; i++)
        {
            r[i] = a[i] + scale * b[i];
        }
        return r;
    }

    private static float[] Norm(ConformerLayerConfig c, float[] x, Tensor w, Tensor? b) => c.Norm == ConformerNormKind.RmsNorm
        ? Rms(x, ToArray(w), c.NormEps, Dim) : LayerNorm(x, ToArray(w), ToArray(b!), c.NormEps);

    private static float[] Rms(float[] x, float[] w, float eps, int width)
    {
        float[] r = new float[x.Length];
        for (int row = 0; row < x.Length / width; row++)
        {
            double s = 0;
            for (int i = 0; i < width; i++) s += (double)x[row * width + i] * x[row * width + i];
            float inv = (float)(1.0 / Math.Sqrt(s / width + eps));
            for (int i = 0; i < width; i++) r[row * width + i] = x[row * width + i] * inv * w[i];
        }
        return r;
    }

    private static float[] LayerNorm(float[] x, float[] w, float[] b, float eps)
    {
        float[] r = new float[x.Length];
        for (int row = 0; row < x.Length / Dim; row++)
        {
            double mean = 0, var = 0;
            for (int i = 0; i < Dim; i++) mean += x[row * Dim + i];
            mean /= Dim;
            for (int i = 0; i < Dim; i++) var += (x[row * Dim + i] - mean) * (x[row * Dim + i] - mean);
            var /= Dim;
            for (int i = 0; i < Dim; i++) r[row * Dim + i] = (float)((x[row * Dim + i] - mean) / Math.Sqrt(var + eps)) * w[i] + b[i];
        }
        return r;
    }

    private static float[] Linear(float[] x, int rows, Tensor w, Tensor? b)
    {
        int outDim = (int)w.Shape[0], inDim = (int)w.Shape[1];
        float[] wv = ToArray(w);
        float[]? bv = b is null ? null : ToArray(b);
        float[] r = new float[rows * outDim];
        for (int t = 0; t < rows; t++)
        {
            for (int o = 0; o < outDim; o++)
            {
                double s = bv is null ? 0 : bv[o];
                for (int i = 0; i < inDim; i++) s += (double)x[t * inDim + i] * wv[o * inDim + i];
                r[t * outDim + o] = (float)s;
            }
        }
        return r;
    }

    private static float Silu(float v) => v / (1f + MathF.Exp(-v));

    private static float GeluErf(float v) => 0.5f * v * (1f + (float)Erf(v / Math.Sqrt(2)));

    private static double Erf(double x)
    {
        double t = 1.0 / (1.0 + 0.3275911 * Math.Abs(x));
        double y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.Exp(-x * x);
        return x >= 0 ? y : -y;
    }

    private static float[] FeedForward(ConformerFeedForwardWeights w, ConformerLayerConfig c, float[] x)
    {
        float[] n = Norm(c, x, w.NormWeight, w.NormBias);
        float[] up = Linear(n, Tokens, w.Up, w.UpBias);
        float[] act = new float[up.Length];
        if (c.FeedForward == ConformerFeedForwardKind.Gated)
        {
            float[] gate = Linear(n, Tokens, w.Gate!, w.GateBias);
            for (int i = 0; i < act.Length; i++) act[i] = Silu(gate[i]) * up[i];
        }
        else
        {
            for (int i = 0; i < act.Length; i++) act[i] = GeluErf(up[i]);
        }
        return Linear(act, Tokens, w.Down, w.DownBias);
    }

    private static float[] Attention(ConformerLayerWeights w, ConformerLayerConfig c, float[] x)
    {
        float[] n = Norm(c, x, w.AttentionNormWeight, w.AttentionNormBias);
        float[] q = Linear(n, Tokens, w.Query, w.QueryBias);
        float[] k = Linear(n, Tokens, w.Key, w.KeyBias);
        float[] v = Linear(n, Tokens, w.Value, w.ValueBias);
        if (c.QkNorm)
        {
            q = Rms(q, ToArray(w.QueryNormWeight!), c.QkNormEps!.Value, HeadDim);
            k = Rms(k, ToArray(w.KeyNormWeight!), c.QkNormEps!.Value, HeadDim);
        }
        Rope(q, c.RopeTheta);
        Rope(k, c.RopeTheta);
        float[] o = new float[Tokens * Dim];
        for (int h = 0; h < Heads; h++)
        {
            for (int t = 0; t < Tokens; t++)
            {
                double[] s = new double[Tokens];
                double max = double.NegativeInfinity;
                for (int u = 0; u < Tokens; u++)
                {
                    double dot = 0;
                    for (int d = 0; d < HeadDim; d++) dot += (double)q[t * Dim + h * HeadDim + d] * k[u * Dim + h * HeadDim + d];
                    s[u] = dot / Math.Sqrt(HeadDim);
                    max = Math.Max(max, s[u]);
                }
                double sum = 0;
                for (int u = 0; u < Tokens; u++) { s[u] = Math.Exp(s[u] - max); sum += s[u]; }
                for (int d = 0; d < HeadDim; d++)
                {
                    double acc = 0;
                    for (int u = 0; u < Tokens; u++) acc += s[u] / sum * v[u * Dim + h * HeadDim + d];
                    o[t * Dim + h * HeadDim + d] = (float)acc;
                }
            }
        }
        return Linear(o, Tokens, w.Output, w.OutputBias);
    }

    private static void Rope(float[] x, float theta)
    {
        int half = HeadDim / 2;
        for (int t = 0; t < Tokens; t++)
        {
            for (int h = 0; h < Heads; h++)
            {
                for (int j = 0; j < half; j++)
                {
                    double angle = t / Math.Pow(theta, 2.0 * j / HeadDim);
                    int a = t * Dim + h * HeadDim + j, b = a + half;
                    float xa = x[a], xb = x[b];
                    x[a] = (float)(xa * Math.Cos(angle) - xb * Math.Sin(angle));
                    x[b] = (float)(xb * Math.Cos(angle) + xa * Math.Sin(angle));
                }
            }
        }
    }

    private static float[] Convolution(Fixture f, ConformerLayerConfig c, float[] x)
    {
        ConformerLayerWeights w = f.W;
        float[] n = Norm(c, x, w.ConvNormWeight, w.ConvNormBias);
        float[] expand = Linear(n, Tokens, Flatten(w.ConvPointwise1), w.ConvPointwise1Bias);
        float[] glu = new float[Tokens * Dim];
        for (int t = 0; t < Tokens; t++)
        {
            for (int d = 0; d < Dim; d++)
            {
                glu[t * Dim + d] = expand[t * 2 * Dim + d] * (1f / (1f + MathF.Exp(-expand[t * 2 * Dim + Dim + d])));
            }
        }
        // The reference convolves the raw depthwise taps and applies the batch norm by itself, so it also checks the load-time fold.
        float[] taps = ToArray(f.RawDepthwise);
        float[] bias = f.RawDepthwiseBias is null ? new float[Dim] : ToArray(f.RawDepthwiseBias);
        float[] conv = new float[Tokens * Dim];
        for (int t = 0; t < Tokens; t++)
        {
            for (int d = 0; d < Dim; d++)
            {
                double s = bias[d];
                for (int j = 0; j < Kernel; j++)
                {
                    int u = t + j - Kernel / 2;
                    if (u >= 0 && u < Tokens) s += (double)glu[u * Dim + d] * taps[d * Kernel + j];
                }
                conv[t * Dim + d] = (float)s;
            }
        }
        float[] act = new float[conv.Length];
        if (c.ConvNorm == ConformerConvNormKind.FoldedBatchNorm)
        {
            for (int t = 0; t < Tokens; t++)
            {
                for (int d = 0; d < Dim; d++)
                {
                    float normed = (conv[t * Dim + d] - f.Mean[d]) / MathF.Sqrt(f.Var[d] + BatchNormEps) * f.Gamma[d] + f.Beta[d];
                    act[t * Dim + d] = Silu(normed);
                }
            }
        }
        else
        {
            float[] ln = LayerNorm(conv, ToArray(w.ConvInnerNormWeight!), ToArray(w.ConvInnerNormBias!), c.NormEps);
            for (int i = 0; i < act.Length; i++) act[i] = GeluErf(ln[i]);
        }
        return Linear(act, Tokens, Flatten(w.ConvPointwise2), w.ConvPointwise2Bias);
    }

    private static unsafe Tensor Flatten(Tensor pointwise)
    {
        Tensor matrix = new(new TensorShape(pointwise.Shape[0], pointwise.Shape[1]), DType.F32);
        new ReadOnlySpan<float>(pointwise.DataPointer, (int)pointwise.Shape.ElementCount).CopyTo(
            new Span<float>(matrix.DataPointer, (int)pointwise.Shape.ElementCount));
        return matrix;
    }

    private sealed class Fixture
    {
        public required ConformerLayerWeights W { get; init; }
        public required Tensor RawDepthwise { get; init; }
        public Tensor? RawDepthwiseBias { get; init; }
        public required float[] Gamma { get; init; }
        public required float[] Beta { get; init; }
        public required float[] Mean { get; init; }
        public required float[] Var { get; init; }
        public ConformerLayerWeights Weights => W;

        public ConformerLayer Layer(ConformerLayerConfig config) => new(config, W);

        public static Fixture Build(ConformerLayerTests t, ConformerLayerConfig c)
        {
            bool rms = c.Norm == ConformerNormKind.RmsNorm;
            bool swiglu = c.FeedForward == ConformerFeedForwardKind.Gated;
            ConformerFeedForwardWeights Ff() => new()
            {
                NormWeight = t.Positive1D(Dim), NormBias = rms ? null : t.Random1D(Dim),
                Gate = swiglu ? t.Random2D(Inner, Dim) : null, GateBias = swiglu ? t.Random1D(Inner) : null,
                Up = t.Random2D(Inner, Dim), UpBias = t.Random1D(Inner), Down = t.Random2D(Dim, Inner), DownBias = t.Random1D(Dim),
            };
            Tensor rawTaps = t.Random3D(Dim, 1, Kernel);
            Tensor? rawBias = c.ConvBias ? t.Random1D(Dim) : null;
            float[] gamma = ToArray(t.Positive1D(Dim)), beta = ToArray(t.Random1D(Dim)), mean = ToArray(t.Random1D(Dim)), variance = ToArray(t.Positive1D(Dim));
            Tensor depthwise = rawTaps;
            Tensor? depthwiseBias = rawBias;
            if (c.ConvNorm == ConformerConvNormKind.FoldedBatchNorm)
            {
                using Tensor g = FromArray(gamma), b = FromArray(beta), m = FromArray(mean), v = FromArray(variance);
                (depthwise, depthwiseBias) = ConformerWeightFolding.FoldBatchNorm(rawTaps, rawBias, g, b, m, v, BatchNormEps);
            }
            ConformerLayerWeights weights = new()
            {
                FeedForward1 = Ff(), FeedForward2 = Ff(),
                AttentionNormWeight = t.Positive1D(Dim), AttentionNormBias = rms ? null : t.Random1D(Dim),
                Query = t.Random2D(Dim, Dim), QueryBias = c.AttentionInputBias ? t.Random1D(Dim) : null,
                Key = t.Random2D(Dim, Dim), KeyBias = c.AttentionInputBias ? t.Random1D(Dim) : null,
                Value = t.Random2D(Dim, Dim), ValueBias = c.AttentionInputBias ? t.Random1D(Dim) : null,
                Output = t.Random2D(Dim, Dim), OutputBias = t.Random1D(Dim),
                QueryNormWeight = c.QkNorm ? t.Positive1D(HeadDim) : null, KeyNormWeight = c.QkNorm ? t.Positive1D(HeadDim) : null,
                ConvNormWeight = t.Positive1D(Dim), ConvNormBias = rms ? null : t.Random1D(Dim),
                ConvPointwise1 = t.Random3D(2 * Dim, Dim, 1), ConvPointwise1Bias = c.ConvBias ? t.Random1D(2 * Dim) : null,
                ConvDepthwise = depthwise, ConvDepthwiseBias = depthwiseBias,
                ConvInnerNormWeight = c.ConvNorm == ConformerConvNormKind.LayerNorm ? t.Positive1D(Dim) : null,
                ConvInnerNormBias = c.ConvNorm == ConformerConvNormKind.LayerNorm ? t.Random1D(Dim) : null,
                ConvPointwise2 = t.Random3D(Dim, Dim, 1), ConvPointwise2Bias = c.ConvBias ? t.Random1D(Dim) : null,
                FinalNormWeight = c.FinalNorm ? t.Positive1D(Dim) : null, FinalNormBias = c.FinalNorm ? t.Random1D(Dim) : null,
            };
            return new Fixture { W = weights, RawDepthwise = rawTaps, RawDepthwiseBias = rawBias, Gamma = gamma, Beta = beta, Mean = mean, Var = variance };
        }

        private static unsafe Tensor FromArray(float[] values)
        {
            Tensor tensor = new(new TensorShape(values.Length), DType.F32);
            values.CopyTo(new Span<float>(tensor.DataPointer, values.Length));
            return tensor;
        }
    }
}
