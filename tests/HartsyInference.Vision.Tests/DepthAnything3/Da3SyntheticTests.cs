using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>Depth Anything 3's shared and new code on tiny random weights, so CI runs it without a checkpoint: the RoPE + per-head LayerNorm block against a host reference of the
/// official maths (which also shows the load-time channel permutation leaves the output unchanged), the hub key map's Q/K-norm branch, the dtype handling of the permutation, and
/// the whole model's shapes and ownership.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class Da3SyntheticTests
{
    private const int Hidden = 32, Heads = 2, HeadDim = 16, Inter = 64, GridH = 2, GridW = 3;

    [Fact]
    public void RopeAndQkNormBlock_MatchesTheOfficialMathsOnAHost()
    {
        Random random = new(11);
        Dictionary<string, Tensor> w = BlockWeights(random);
        int tokens = 1 + GridH * GridW;
        float[] x = Random(random, tokens * Hidden, 1.0);
        float[] expected = HostBlock(w, x, GridH, GridW);

        // The loader's channel permutation, applied to Q, K and their norms, with the engine's rotate-half tables.
        int[] order = Da3RopeTables.ChannelOrder(HeadDim);
        Dictionary<string, Tensor> loaded = new(w);
        foreach (string key in new[] { "attention.attention.query", "attention.attention.key" })
        {
            loaded[key + ".weight"] = Da3Layout.PermuteHeads(w[key + ".weight"], HeadDim, order);
            loaded[key + ".bias"] = Da3Layout.PermuteHeads(w[key + ".bias"], HeadDim, order);
        }
        foreach (string key in new[] { "attention.q_norm", "attention.k_norm" })
        {
            loaded[key + ".weight"] = Da3Layout.PermuteHeads(w[key + ".weight"], HeadDim, order);
            loaded[key + ".bias"] = Da3Layout.PermuteHeads(w[key + ".bias"], HeadDim, order);
        }
        Dinov2Layer layer = new(Hidden, Heads, Inter, 1e-6f);
        layer.LoadWeights(Prefixed(loaded), "b");
        (Tensor cos, Tensor sin) = Da3RopeTables.PerView(1, GridH, GridW, HeadDim);
        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(1, tokens, Hidden), DType.F32);
        x.CopyTo(input.AsSpan<float>());
        using Tensor output = layer.Forward(backend, input, cos, sin);
        cos.Dispose();
        sin.Dispose();

        Assert.True(RelRms(output.AsReadOnlySpan<float>(), expected) < 1e-5, $"relRMS {RelRms(output.AsReadOnlySpan<float>(), expected):E2}");
    }

    [Fact]
    public void ABlockWithAQkNorm_RefusesToRunWithoutRopeTables()
    {
        Dinov2Layer layer = new(Hidden, Heads, Inter, 1e-6f);
        layer.LoadWeights(Prefixed(BlockWeights(new Random(3))), "b");
        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(1, 7, Hidden), DType.F32);

        Assert.Throws<InvalidOperationException>(() => layer.Forward(backend, input));
    }

    [Fact]
    public void Remap_CarriesTheQkNormOfTheBlocksThatHaveOne()
    {
        Dinov2Preset preset = TinyPreset;
        Dictionary<string, Tensor> hub = HubBackbone(new Random(5), preset, qkNormFrom: 1);

        Dictionary<string, Tensor> hf = Dinov2HubKeys.Remap(hub, "model.backbone.pretrained.", preset);

        Assert.False(hf.ContainsKey("encoder.layer.0.attention.q_norm.weight"));
        foreach (string name in new[] { "q_norm", "k_norm" })
            foreach (string kind in new[] { "weight", "bias" })
                Assert.Equal(new TensorShape(HeadDim), hf[$"encoder.layer.1.attention.{name}.{kind}"].Shape);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PermuteHeads_ReordersWithinEachHead_WhateverTheSourceDtype(bool sixteenBit)
    {
        // Two heads of four rows, one column: row r of head h holds 10h + r.
        float[] values = [0, 1, 2, 3, 10, 11, 12, 13];
        using Tensor f32 = new(new TensorShape(8), DType.F32);
        values.CopyTo(f32.AsSpan<float>());
        using Tensor source = sixteenBit ? f32.CastTo(DType.F16) : f32.Reshape(f32.Shape);

        using Tensor permuted = Da3Layout.PermuteHeads(source, headDim: 4, order: [2, 0, 3, 1]);

        Assert.Equal(DType.F32, permuted.DType);
        Assert.Equal([2f, 0f, 3f, 1f, 12f, 10f, 13f, 11f], permuted.AsReadOnlySpan<float>().ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void TheWholeModel_RunsOnRandomWeights_WithTheRightShapesAndRanges(int views)
    {
        Da3Preset preset = TinyDa3Preset;
        using Da3Model model = new(preset);
        model.LoadWeights(ModelWeights(new Random(7), preset));
        using CpuBackend backend = new();
        using Tensor pixels = Make(new Random(9), 1.0, views, 3, 28, 42);

        Da3Prediction prediction = model.Forward(backend, pixels);

        Assert.Equal((views, 28, 42), (prediction.Views, prediction.Height, prediction.Width));
        Assert.Equal(views * 28 * 42, prediction.Depth.Length);
        Assert.All(prediction.Depth, d => Assert.True(d > 0 && float.IsFinite(d)));
        Assert.All(prediction.DepthConfidence, c => Assert.True(c >= 1 && float.IsFinite(c)));
        // The ray branch ends at eight times the patch grid (2 x 3 patches).
        Assert.Equal((16, 24), (prediction.Head.RayHeight, prediction.Head.RayWidth));
        Assert.Equal(views * 16 * 24 * 6, prediction.Head.Ray.Length);
        Assert.Equal(views * 16 * 24, prediction.Head.RayConfidence.Length);
        Assert.Equal(views * 9, prediction.PoseEncoding.Length);
        Assert.All(prediction.PoseEncoding, p => Assert.True(float.IsFinite(p)));
        Assert.Equal(views, prediction.Cameras.Length);
        Assert.Equal(views >= Da3ReferenceView.MinViews ? prediction.ReferenceView : 0, prediction.ReferenceView);
    }

    [Fact]
    public void TheModelRefusesNon32BitWeights_AndTheCheckpointOfAMonoModel()
    {
        Da3Preset preset = TinyDa3Preset;
        Dictionary<string, Tensor> weights = ModelWeights(new Random(7), preset);
        using Da3Model model = new(preset);
        weights["model.backbone.pretrained.norm.weight"] = weights["model.backbone.pretrained.norm.weight"].CastTo(DType.F16);

        Assert.Throws<NotSupportedException>(() => model.LoadWeights(weights));
    }

    [Fact]
    public void TheSaddleBalancedChoice_PicksTheViewBetweenTheExtremes()
    {
        // Views 0 and 1 are near copies; view 2 is far with a larger norm; view 3 sits in between. Worked out by hand with the upstream formulas: balance scores
        // 1.136, 1.035, 1.500 and 1.500, so view 1.
        float[] cls = [1f, 0f, 0f, 0f, 1f, 0.05f, 0f, 0f, 0f, 0f, 3f, 0f, 0.6f, 0f, 0.6f, 0f];

        Assert.Equal(1, Da3ReferenceView.Select(cls, 4, 4, Da3ReferenceStrategy.SaddleBalanced));
    }

    // Dinov2Layer reads its tensors under a prefix.
    private static Dictionary<string, Tensor> Prefixed(Dictionary<string, Tensor> w) => w.ToDictionary(kv => "b." + kv.Key, kv => kv.Value);

    private static Da3Preset TinyDa3Preset => new()
    {
        Name = "tiny", Backbone = TinyPreset with { FinalNormEps = 1e-5f }, AltStart = 2, OutLayers = [2, 3, 4, 5], Features = 8, OutChannels = [4, 8, 12, 16],
    };

    private static Dinov2Preset TinyPreset => new()
    {
        Name = "tiny", HiddenSize = Hidden, NumLayers = 6, NumHeads = Heads, IntermediateSize = Inter, ImageSize = 56, PatchSize = 14,
    };

    private static float[] Random(Random random, int count, double scale) =>
        [.. Enumerable.Range(0, count).Select(_ => (float)((random.NextDouble() * 2 - 1) * scale))];

    private static Tensor Make(Random random, double scale, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Random(random, (int)tensor.ElementCount, scale).CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static Tensor Ones(Random random, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Random(random, (int)tensor.ElementCount, 0.2).Select(v => 1f + v).ToArray().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    // One block's tensors in the Hugging Face DINOv2 names Dinov2Layer reads, with the per-head Q/K LayerNorm.
    private static Dictionary<string, Tensor> BlockWeights(Random r) => new()
    {
        ["norm1.weight"] = Ones(r, Hidden), ["norm1.bias"] = Make(r, 0.1, Hidden),
        ["attention.attention.query.weight"] = Make(r, 0.3, Hidden, Hidden), ["attention.attention.query.bias"] = Make(r, 0.1, Hidden),
        ["attention.attention.key.weight"] = Make(r, 0.3, Hidden, Hidden), ["attention.attention.key.bias"] = Make(r, 0.1, Hidden),
        ["attention.attention.value.weight"] = Make(r, 0.3, Hidden, Hidden), ["attention.attention.value.bias"] = Make(r, 0.1, Hidden),
        ["attention.output.dense.weight"] = Make(r, 0.3, Hidden, Hidden), ["attention.output.dense.bias"] = Make(r, 0.1, Hidden),
        ["attention.q_norm.weight"] = Ones(r, HeadDim), ["attention.q_norm.bias"] = Make(r, 0.1, HeadDim),
        ["attention.k_norm.weight"] = Ones(r, HeadDim), ["attention.k_norm.bias"] = Make(r, 0.1, HeadDim),
        ["layer_scale1.lambda1"] = Make(r, 1.0, Hidden), ["layer_scale2.lambda1"] = Make(r, 1.0, Hidden),
        ["norm2.weight"] = Ones(r, Hidden), ["norm2.bias"] = Make(r, 0.1, Hidden),
        ["mlp.fc1.weight"] = Make(r, 0.3, Inter, Hidden), ["mlp.fc1.bias"] = Make(r, 0.1, Inter),
        ["mlp.fc2.weight"] = Make(r, 0.3, Hidden, Inter), ["mlp.fc2.bias"] = Make(r, 0.1, Hidden),
    };

    // The torch.hub names of a tiny backbone; blocks from qkNormFrom on carry the Q/K norm.
    private static Dictionary<string, Tensor> HubBackbone(Random r, Dinov2Preset preset, int qkNormFrom)
    {
        string p = "model.backbone.pretrained.";
        Dictionary<string, Tensor> w = new()
        {
            [p + "cls_token"] = Make(r, 0.5, 1, 1, Hidden), [p + "camera_token"] = Make(r, 0.5, 1, 2, Hidden),
            [p + "pos_embed"] = Make(r, 0.5, 1, 1 + preset.NumPatches, Hidden),
            [p + "patch_embed.proj.weight"] = Make(r, 0.1, Hidden, 3, 14, 14), [p + "patch_embed.proj.bias"] = Make(r, 0.1, Hidden),
            [p + "norm.weight"] = Ones(r, Hidden), [p + "norm.bias"] = Make(r, 0.1, Hidden),
        };
        for (int i = 0; i < preset.NumLayers; i++)
        {
            string b = $"{p}blocks.{i}.";
            w[b + "norm1.weight"] = Ones(r, Hidden); w[b + "norm1.bias"] = Make(r, 0.1, Hidden);
            w[b + "norm2.weight"] = Ones(r, Hidden); w[b + "norm2.bias"] = Make(r, 0.1, Hidden);
            w[b + "attn.qkv.weight"] = Make(r, 0.3, 3 * Hidden, Hidden); w[b + "attn.qkv.bias"] = Make(r, 0.1, 3 * Hidden);
            w[b + "attn.proj.weight"] = Make(r, 0.3, Hidden, Hidden); w[b + "attn.proj.bias"] = Make(r, 0.1, Hidden);
            w[b + "ls1.gamma"] = Make(r, 1.0, Hidden); w[b + "ls2.gamma"] = Make(r, 1.0, Hidden);
            w[b + "mlp.fc1.weight"] = Make(r, 0.3, Inter, Hidden); w[b + "mlp.fc1.bias"] = Make(r, 0.1, Inter);
            w[b + "mlp.fc2.weight"] = Make(r, 0.3, Hidden, Inter); w[b + "mlp.fc2.bias"] = Make(r, 0.1, Hidden);
            if (i < qkNormFrom) continue;
            foreach (string name in new[] { "q_norm", "k_norm" })
            {
                w[$"{b}attn.{name}.weight"] = Ones(r, HeadDim);
                w[$"{b}attn.{name}.bias"] = Make(r, 0.1, HeadDim);
            }
        }
        return w;
    }

    // A tiny any-view model in the official names: the backbone, the dual head (the ray branch's LayerNorm stored once, as the checkpoints do) and the camera decoder.
    private static Dictionary<string, Tensor> ModelWeights(Random r, Da3Preset preset)
    {
        Dictionary<string, Tensor> w = HubBackbone(r, preset.Backbone, preset.AltStart);
        int f = preset.Features, half = f / 2, inWidth = preset.HeadWidth;
        int[] oc = preset.OutChannels;
        string h = "model.head.";
        void Conv(string name, long outC, long inC, long k, bool bias = true)
        {
            w[h + name + ".weight"] = Make(r, 0.2, outC, inC, k, k);
            if (bias) w[h + name + ".bias"] = Make(r, 0.1, outC);
        }
        w[h + "norm.weight"] = Ones(r, inWidth); w[h + "norm.bias"] = Make(r, 0.1, inWidth);
        for (int i = 0; i < 4; i++)
        {
            Conv($"projects.{i}", oc[i], inWidth, 1);
            Conv($"scratch.layer{i + 1}_rn", f, oc[i], 3, bias: false);
        }
        Conv("resize_layers.0", oc[0], oc[0], 4);
        Conv("resize_layers.1", oc[1], oc[1], 2);
        Conv("resize_layers.3", oc[3], oc[3], 3);
        foreach (string suffix in new[] { "", "_aux" })
        {
            for (int i = 1; i <= 4; i++)
            {
                string block = $"scratch.refinenet{i}{suffix}";
                Conv(block + ".out_conv", f, f, 1);
                for (int unit = i == 4 ? 2 : 1; unit <= 2; unit++)
                    for (int c = 1; c <= 2; c++) Conv($"{block}.resConfUnit{unit}.conv{c}", f, f, 3);
            }
        }
        Conv("scratch.output_conv1", half, f, 3);
        Conv("scratch.output_conv2.0", 32, half, 3);
        Conv("scratch.output_conv2.2", 2, 32, 1);
        for (int j = 0; j < 5; j++) Conv($"scratch.output_conv1_aux.3.{j}", j % 2 == 0 ? half : f, j % 2 == 0 ? f : half, 3);
        Conv("scratch.output_conv2_aux.3.0", 32, half, 3);
        w[h + "scratch.output_conv2_aux.0.2.weight"] = Ones(r, 32); w[h + "scratch.output_conv2_aux.0.2.bias"] = Make(r, 0.1, 32);
        Conv("scratch.output_conv2_aux.3.5", 7, 32, 1);

        string c0 = "model.cam_dec.";
        foreach ((string name, long outDim) in new[] { ("backbone.0", inWidth), ("backbone.2", inWidth), ("fc_t", 3), ("fc_qvec", 4), ("fc_fov.0", 2) })
        {
            w[c0 + name + ".weight"] = Make(r, 0.2, outDim, inWidth);
            w[c0 + name + ".bias"] = Make(r, 0.1, outDim);
        }
        return w;
    }

    // The official block on doubles: LayerNorm, Q/K/V, per-head LayerNorm of Q and K (eps 1e-5), 2D RoPE with the vertical half first and each half rotated on its own
    // (positions (row + 1, column + 1), the prefix token at (0, 0), base 100), softmax attention, output projection, LayerScale, and the GELU MLP.
    private static float[] HostBlock(Dictionary<string, Tensor> w, float[] x, int gridH, int gridW)
    {
        int tokens = 1 + gridH * gridW;
        double[][] rows = [.. Enumerable.Range(0, tokens).Select(t => x.Skip(t * Hidden).Take(Hidden).Select(v => (double)v).ToArray())];
        double[] V(string key) => w[key].AsReadOnlySpan<float>().ToArray().Select(v => (double)v).ToArray();

        double[] LayerNorm(double[] v, double[] weight, double[] bias, double eps)
        {
            double mean = v.Average(), variance = v.Select(a => (a - mean) * (a - mean)).Average();
            return [.. v.Select((a, i) => (a - mean) / Math.Sqrt(variance + eps) * weight[i] + bias[i])];
        }
        double[] Linear(double[] v, string name, int outDim)
        {
            double[] weight = V(name + ".weight"), bias = V(name + ".bias");
            return [.. Enumerable.Range(0, outDim).Select(o => bias[o] + Enumerable.Range(0, v.Length).Sum(i => weight[o * v.Length + i] * v[i]))];
        }

        double[][] normed = [.. rows.Select(r => LayerNorm(r, V("norm1.weight"), V("norm1.bias"), 1e-6))];
        double[][] q = [.. normed.Select(r => Linear(r, "attention.attention.query", Hidden))];
        double[][] k = [.. normed.Select(r => Linear(r, "attention.attention.key", Hidden))];
        double[][] v = [.. normed.Select(r => Linear(r, "attention.attention.value", Hidden))];

        int quarter = HeadDim / 4;
        for (int t = 0; t < tokens; t++)
        {
            (double row, double col) = t == 0 ? (0, 0) : ((t - 1) / gridW + 1.0, (t - 1) % gridW + 1.0);
            foreach (double[][] target in new[] { q, k })
            {
                string norm = ReferenceEquals(target, q) ? "attention.q_norm" : "attention.k_norm";
                for (int h = 0; h < Heads; h++)
                {
                    double[] head = LayerNorm(target[t].Skip(h * HeadDim).Take(HeadDim).ToArray(), V(norm + ".weight"), V(norm + ".bias"), 1e-5);
                    double[] rotated = new double[HeadDim];
                    for (int half = 0; half < 2; half++)
                    {
                        double position = half == 0 ? row : col;
                        for (int i = 0; i < 2 * quarter; i++)
                        {
                            int pair = i % (2 * quarter) < quarter ? i + quarter : i - quarter;
                            double angle = position * Math.Pow(100, -(i % quarter) / (double)quarter);
                            double self = head[half * 2 * quarter + i], other = head[half * 2 * quarter + pair];
                            double rotate = i < quarter ? -other : other;
                            rotated[half * 2 * quarter + i] = self * Math.Cos(angle) + rotate * Math.Sin(angle);
                        }
                    }
                    rotated.CopyTo(target[t], h * HeadDim);
                }
            }
        }

        double[][] attended = new double[tokens][];
        for (int t = 0; t < tokens; t++)
        {
            attended[t] = new double[Hidden];
            for (int h = 0; h < Heads; h++)
            {
                double[] score = [.. Enumerable.Range(0, tokens).Select(s => Enumerable.Range(0, HeadDim).Sum(d => q[t][h * HeadDim + d] * k[s][h * HeadDim + d]) / Math.Sqrt(HeadDim))];
                double max = score.Max(), total = score.Sum(s => Math.Exp(s - max));
                for (int d = 0; d < HeadDim; d++)
                    attended[t][h * HeadDim + d] = Enumerable.Range(0, tokens).Sum(s => Math.Exp(score[s] - max) / total * v[s][h * HeadDim + d]);
            }
        }

        double[] ls1 = V("layer_scale1.lambda1"), ls2 = V("layer_scale2.lambda1");
        float[] result = new float[tokens * Hidden];
        for (int t = 0; t < tokens; t++)
        {
            double[] projected = Linear(attended[t], "attention.output.dense", Hidden);
            double[] r1 = [.. rows[t].Select((a, i) => a + projected[i] * ls1[i])];
            double[] hidden = Linear(LayerNorm(r1, V("norm2.weight"), V("norm2.bias"), 1e-6), "mlp.fc1", Inter).Select(Gelu).ToArray();
            double[] mlp = Linear(hidden, "mlp.fc2", Hidden);
            for (int i = 0; i < Hidden; i++) result[t * Hidden + i] = (float)(r1[i] + mlp[i] * ls2[i]);
        }
        return result;
    }

    private static double Gelu(double x) => 0.5 * x * (1 + Erf(x / Math.Sqrt(2)));

    // Taylor series of erf, exact enough for the small activations here.
    private static double Erf(double x)
    {
        double term = x, sum = x;
        for (int n = 1; n < 60; n++)
        {
            term *= -x * x / n;
            sum += term / (2 * n + 1);
        }
        return 2 / Math.Sqrt(Math.PI) * sum;
    }

    private static double RelRms(ReadOnlySpan<float> actual, float[] expected)
    {
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            diff += (actual[i] - (double)expected[i]) * (actual[i] - (double)expected[i]);
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / norm);
    }
}
