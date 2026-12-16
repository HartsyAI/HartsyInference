using HartsyInference.Audio.Layers.Conformer;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Layers;

/// <summary>The shared Conformer layer against the upstream encoder block: <c>CohereAsrV2EncoderBlock</c> of transformers @ 1d95f4f0, run unchanged
/// in the reference image on a tiny random block (width 32, 4 heads, kernel 5; <c>make_block_fixture.py</c>) over 11 frames of which 9 are valid, with
/// the padding masks the upstream encoder builds. The input is small, so the RMS epsilon (1e-5) matters: 1e-6 must fail. Masking matters too: the
/// unmasked result differs from the masked one by 1.6 (absolute) on the valid frames, so a layer that ignores <c>validFrames</c> must fail.</summary>
public sealed class ConformerLayerUpstreamTests(ITestOutputHelper output)
{
    private const int Frames = 11, Dim = 32, Heads = 4, HeadDim = 8, Inner = 48, Kernel = 5;

    /// <summary>Measured on the CPU backend, 2026-12-16 (relative L2 over the valid rows): 2.9e-7 masked, 3.1e-7 unmasked.</summary>
    private const double Bound = 1e-6;

    private static ConformerLayerConfig Config(float normEps = 1e-5f) => new()
    {
        Dim = Dim, Heads = Heads, HeadDim = HeadDim, Intermediate = Inner, ConvKernel = Kernel,
        Norm = ConformerNormKind.RmsNorm, FeedForward = ConformerFeedForwardKind.Gated, FeedForwardActivation = ConformerActivation.Silu,
        ConvNorm = ConformerConvNormKind.FoldedBatchNorm, ConvActivation = ConformerActivation.Silu,
        AttentionInputBias = false, AttentionOutputBias = true, FeedForwardBias = true, ConvBias = true, QkNorm = true, QkNormEps = normEps,
        NormEps = normEps,
    };

    private sealed class Fixture : IDisposable
    {
        private readonly SafeTensorsLoader _loader = new();
        private readonly List<Tensor> _folded = [];
        public Dictionary<string, Tensor> T { get; }
        public int Valid { get; }

        public Fixture()
        {
            _loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Conformer", "cohere_block.safetensors"));
            T = _loader.GetAllTensors();
            Valid = (int)T["valid_frames"].AsReadOnlySpan<long>()[0];
        }

        public ConformerLayerWeights Weights()
        {
            Tensor Get(string name) => T["w." + name];
            ConformerFeedForwardWeights Ff(string prefix) => new()
            {
                NormWeight = Get($"norm_{prefix}.weight"), Gate = Get($"{prefix}.gate_proj.weight"), GateBias = Get($"{prefix}.gate_proj.bias"),
                Up = Get($"{prefix}.up_proj.weight"), UpBias = Get($"{prefix}.up_proj.bias"), Down = Get($"{prefix}.down_proj.weight"),
                DownBias = Get($"{prefix}.down_proj.bias"),
            };
            (Tensor taps, Tensor bias) = ConformerWeightFolding.FoldBatchNorm(Get("conv.depthwise_conv.weight"), Get("conv.depthwise_conv.bias"),
                Get("conv.norm.weight"), Get("conv.norm.bias"), Get("conv.norm.running_mean"), Get("conv.norm.running_var"), 1e-5f);
            _folded.Add(taps);
            _folded.Add(bias);
            return new ConformerLayerWeights
            {
                FeedForward1 = Ff("feed_forward1"), FeedForward2 = Ff("feed_forward2"),
                AttentionNormWeight = Get("norm_self_att.weight"),
                Query = Get("self_attn.q_proj.weight"), Key = Get("self_attn.k_proj.weight"), Value = Get("self_attn.v_proj.weight"),
                Output = Get("self_attn.o_proj.weight"), OutputBias = Get("self_attn.o_proj.bias"),
                QueryNormWeight = Get("self_attn.q_norm.weight"), KeyNormWeight = Get("self_attn.k_norm.weight"),
                ConvNormWeight = Get("norm_conv.weight"),
                ConvPointwise1 = Get("conv.pointwise_conv1.weight"), ConvPointwise1Bias = Get("conv.pointwise_conv1.bias"),
                ConvDepthwise = taps, ConvDepthwiseBias = bias,
                ConvPointwise2 = Get("conv.pointwise_conv2.weight"), ConvPointwise2Bias = Get("conv.pointwise_conv2.bias"),
            };
        }

        public void Dispose()
        {
            foreach (Tensor tensor in _folded)
            {
                tensor.Dispose();
            }
            _loader.Dispose();
        }
    }

    private static float[] Run(IBackend backend, ConformerLayer layer, ConformerLayerConfig config, Tensor x, int validFrames, bool sweep = false)
    {
        using ConformerScratch scratch = new(config, Frames);
        using Tensor output = new(new TensorShape(Frames, Dim), DType.F32);
        layer.Forward(backend, x, output, scratch, validFrames);
        if (sweep)
        {
            // A second call after a sweep of the device's activations: device-only results of the first must not be read back as zeros.
            backend.FreeActivations();
            layer.Forward(backend, x, output, scratch, validFrames);
        }
        return output.AsReadOnlySpan<float>().ToArray();
    }

    private static double Relative(float[] actual, Tensor expected, int rows)
    {
        ReadOnlySpan<float> truth = expected.AsReadOnlySpan<float>();
        double error = 0, norm = 0;
        for (int i = 0; i < rows * Dim; i++)
        {
            double d = actual[i] - truth[i];
            error += d * d;
            norm += (double)truth[i] * truth[i];
            Assert.True(float.IsFinite(actual[i]), $"element {i} is {actual[i]}");
        }
        return Math.Sqrt(error / norm);
    }

    [Fact]
    public void MaskedBlock_MatchesUpstream_OnTheValidFrames()
    {
        using Fixture f = new();
        ConformerLayer layer = new(Config(), f.Weights());
        float[] actual = Run(new CpuBackend(), layer, Config(), f.T["x"], f.Valid);
        double error = Relative(actual, f.T["masked"], f.Valid);
        output.WriteLine($"masked block, {f.Valid} of {Frames} frames valid: relative L2 {error:E3} (bound {Bound:E0})");
        Assert.True(error < Bound, $"{error:E3}");
    }

    [Fact]
    public void UnmaskedBlock_MatchesUpstream_OnEveryFrame()
    {
        using Fixture f = new();
        ConformerLayer layer = new(Config(), f.Weights());
        double error = Relative(Run(new CpuBackend(), layer, Config(), f.T["x"], -1), f.T["unmasked"], Frames);
        output.WriteLine($"unmasked block: relative L2 {error:E3} (bound {Bound:E0})");
        Assert.True(error < Bound, $"{error:E3}");
    }

    [Fact]
    public void IgnoringTheMask_IsFarFromUpstream()
    {
        using Fixture f = new();
        ConformerLayer layer = new(Config(), f.Weights());
        double error = Relative(Run(new CpuBackend(), layer, Config(), f.T["x"], -1), f.T["masked"], f.Valid);
        output.WriteLine($"valid rows without validFrames: relative L2 {error:E3}");
        Assert.True(error > 100 * Bound, $"{error:E3}");
    }

    [Fact]
    public void ASmallerNormEpsilon_IsFarFromUpstream()
    {
        using Fixture f = new();
        ConformerLayerConfig config = Config(normEps: 1e-6f);
        ConformerLayer layer = new(config, f.Weights());
        double error = Relative(Run(new CpuBackend(), layer, config, f.T["x"], f.Valid), f.T["masked"], f.Valid);
        output.WriteLine($"eps 1e-6 instead of 1e-5: relative L2 {error:E3}");
        Assert.True(error > 10 * Bound, $"{error:E3}");
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void MaskedBlock_OnCuda_MatchesUpstream_AfterASweepBetweenTwoCalls()
    {
        using Fixture f = new();
        ConformerLayer layer = new(Config(), f.Weights());
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        backend.PreloadWeights([.. layer.EnumerateWeights()]);
        double error = Relative(Run(backend, layer, Config(), f.T["x"], f.Valid, sweep: true), f.T["masked"], f.Valid);
        output.WriteLine($"CUDA masked block after a sweep: relative L2 {error:E3} (bound 1e-4)");
        Assert.True(error < 1e-4, $"{error:E3}");
    }

    [Fact]
    public void ABadInput_IsRefused()
    {
        using Fixture f = new();
        ConformerLayer layer = new(Config(), f.Weights());
        CpuBackend backend = new();
        using ConformerScratch shortScratch = new(Config(), Frames - 1);
        using Tensor output = new(new TensorShape(Frames, Dim), DType.F32);
        Assert.Throws<ArgumentException>(() => layer.Forward(backend, f.T["x"], output, shortScratch));
        using ConformerScratch scratch = new(Config(), Frames);
        Assert.Throws<ArgumentException>(() => layer.Forward(backend, f.T["x"], f.T["x"], scratch));
        Assert.Throws<ArgumentOutOfRangeException>(() => layer.Forward(backend, f.T["x"], output, scratch, Frames + 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => layer.Forward(backend, f.T["x"], output, scratch, 0));
    }

    [Fact]
    public void BadWeights_AreRefusedAtConstruction()
    {
        using Fixture f = new();
        ConformerLayerWeights good = f.Weights();
        // A folded batch norm always leaves a bias.
        Assert.Contains("ConvDepthwiseBias",
            Assert.Throws<ArgumentException>(() => new ConformerLayer(Config() with { ConvBias = false }, good with { ConvDepthwiseBias = null })).Message);
        // Shapes are checked.
        Assert.Throws<ArgumentException>(() => new ConformerLayer(Config(), good with { Query = f.T["w.self_attn.o_proj.bias"] }));
        Assert.Throws<ArgumentException>(() => new ConformerLayer(Config(), good with { ConvNormWeight = f.T["w.self_attn.q_norm.weight"] }));
        // The kernel length is checked against the depthwise taps.
        ConformerLayerConfig wrongKernel = Config() with { ConvKernel = 7 };
        Assert.Throws<ArgumentException>(() => new ConformerLayer(wrongKernel, good));
        // Convolution weights must be F32: the Vulkan convolution reads BF16 as F32 without an error.
        using Tensor bf16 = good.ConvPointwise1.CastTo(DType.BF16);
        Assert.Contains("F32", Assert.Throws<ArgumentException>(() => new ConformerLayer(Config(), good with { ConvPointwise1 = bf16 })).Message);
        // Query and key norms need an epsilon.
        Assert.Throws<ArgumentException>(() => new ConformerLayer(Config() with { QkNormEps = null }, good));
    }
}
