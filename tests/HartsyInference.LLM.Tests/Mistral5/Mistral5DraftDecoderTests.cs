using System.Diagnostics;
using System.Globalization;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Mistral5;

public sealed class Mistral5DraftDecoderTests(ITestOutputHelper output)
{
    private const int Width = 32;
    private const string Layer = "mtp_layers.0.";
    private const string Params = """
        {
          "dim": 32, "hidden_dim": 32, "vocab_size": 3,
          "max_position_embeddings": 8, "n_layers": 2,
          "n_heads": 1, "n_kv_heads": 1, "head_dim": 2, "norm_eps": 0.00001,
          "layer_naming_convention": "megatron", "nope": "nope",
          "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16,
          "hybrid_layer_pattern": "*E",
          "dsa": {"n_heads": 2, "head_dim": 4, "topk": 8, "sharing": "full,off", "fp8_kv_cache": true},
          "gdp": {
            "n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 2, "v_head_dim": 2,
            "conv_kernel_size": 4, "num_householder": 3, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": null}
          },
          "moe": {
            "num_experts": 2, "num_experts_per_tok": 1, "expert_hidden_dim": 32, "expert_latent_dim": 32,
            "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID", "experts_fake_quant": "mxfp4",
            "router_bias_space": "logit"
          },
          "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
          "mtp": {
            "n_layers": 1, "depth": 3, "target_activation_layers": "-1", "nope": "nope",
            "norm_strategy": "megatron", "is_moe": true, "shortcut_moe": true,
            "dsa": {"n_heads": 1, "head_dim": 2, "topk": 1, "fp8_indexer": false, "fp8_kv_cache": false}
          }
        }
        """;

    [Fact]
    public void ReadsSeparateDraftIndexerAndRefusesPackedMainCache()
    {
        Mistral5Config target = Mistral5Config.Parse(Params);
        Mistral5Config draft = Mistral5Config.ParseDraft(Params, target);
        Assert.Equal(2, target.IndexHeads);
        Assert.Equal(8, target.IndexTopK);
        Assert.True(target.KeyValueUsesFp8);
        Assert.Equal(1, draft.IndexHeads);
        Assert.Equal(1, draft.IndexTopK);
        Assert.False(draft.KeyValueUsesFp8);
        Assert.Equal(SelectionBiasSpace.Logit, draft.RouterBiasSpace);
        string unsupported = Params.Replace("fp8_kv_cache\": false", "fp8_kv_cache\": true", StringComparison.Ordinal);
        Assert.Throws<NotSupportedException>(() => Mistral5Config.ParseDraft(unsupported, target));
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void DraftMatchesScalarForwardAndRewindsWithoutReplaying()
    {
        string root = Directory.CreateTempSubdirectory("mistral5-mtp-").FullName;
        try
        {
            WriteCheckpoint(root);
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(Path.Combine(root, "draft.safetensors"));
            using CpuBackend backend = new();
            using Tensor embeddingsF32 = Matrix(3, Width, (0, 0, 2f), (0, 1, 0.4f), (1, 0, 1f),
                (1, 1, 3f), (2, 0, 0.5f), (2, 1, 1.5f));
            using Tensor headF32 = Matrix(3, Width, (0, 0, 1f), (1, 1, 1f), (2, 0, 0.25f), (2, 1, -0.5f));
            using Tensor embeddings = embeddingsF32.CastTo(DType.BF16);
            using Tensor head = headF32.CastTo(DType.BF16);
            using Tensor hidden = Matrix(3, Width, (0, 0, 1f), (0, 1, 1f), (1, 0, 1f),
                (1, 1, 2f), (2, 0, 1f), (2, 1, 1f));
            using Tensor logits = new(new TensorShape(3, 3), DType.F32);
            using Mistral5DraftDecoder draft = new(backend, checkpoint, embeddings, head, 3);

            long start = Stopwatch.GetTimestamp();
            using Tensor actual = draft.Append([0, 1, 2], hidden);
            draft.Project(logits, actual);
            double firstMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;

            (double x, double y)[] residuals =
                [Input(2, 0.3984375, 1, 1), Input(1, 3, 1, 2), Input(0.5, 1.5, 1, 1)];
            (double x, double y) firstNorm = Rms(residuals[0]);
            double v0 = RoundBf16(0.1303 * firstNorm.x), v1 = RoundBf16(0.2401 * firstNorm.y);
            for (int row = 0; row < residuals.Length; row++)
            {
                (double x, double y) = ExpectedOutput(residuals[row], v0, v1);
                AssertClose(x, actual.AsReadOnlySpan<float>()[row * Width]);
                AssertClose(y, actual.AsReadOnlySpan<float>()[row * Width + 1]);
                AssertClose(x, logits.AsReadOnlySpan<float>()[row * 3]);
                AssertClose(y, logits.AsReadOnlySpan<float>()[row * 3 + 1]);
                AssertClose(0.25 * x - 0.5 * y, logits.AsReadOnlySpan<float>()[row * 3 + 2]);
            }

            draft.Rewind(0);
            using Tensor previous0 = hidden.SliceRows(0, 1);
            using Tensor previous1 = hidden.SliceRows(1, 1);
            using Tensor previous2 = hidden.SliceRows(2, 1);
            using Tensor prefix = draft.Append([0], previous0);
            using Tensor rejected = draft.Append([2], previous2);
            draft.Rewind(1);
            using Tensor kept = draft.Append([1], previous1);
            using Tensor tail = draft.Append([2], previous2);
            Assert.Equal(3, draft.Length);
            Assert.Equal(actual.AsReadOnlySpan<float>()[..Width].ToArray(), prefix.AsReadOnlySpan<float>().ToArray());
            Assert.Equal(actual.AsReadOnlySpan<float>()[Width..(2 * Width)].ToArray(), kept.AsReadOnlySpan<float>().ToArray());
            Assert.Equal(actual.AsReadOnlySpan<float>()[(2 * Width)..].ToArray(), tail.AsReadOnlySpan<float>().ToArray());
            Assert.NotEqual(kept.AsReadOnlySpan<float>()[0], rejected.AsReadOnlySpan<float>()[0]);

            double[] warm = new double[25];
            for (int i = 0; i < warm.Length; i++)
            {
                draft.Rewind(0);
                start = Stopwatch.GetTimestamp();
                using Tensor result = draft.Append([0, 1, 2], hidden);
                draft.Project(logits, result);
                warm[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            Array.Sort(warm);
            string values = string.Join(", ", logits.AsReadOnlySpan<float>().ToArray().Select(
                static value => value.ToString("G8", CultureInfo.InvariantCulture)));
            output.WriteLine("Synthetic 3-row draft and head, first {0:F3} ms, warm median {1:F3} ms.", firstMs, warm[12]);
            output.WriteLine("Logits [3,3] = [{0}]", values);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static (double x, double y) Input(double e0, double e1, double h0, double h1)
    {
        (double x, double y) e = Rms((e0, e1));
        (double x, double y) h = Rms((h0, h1));
        return (e.x + 0.1 * h.y, 1.25 * e.y + 0.05 * 1.5 * h.x);
    }

    private static (double x, double y) ExpectedOutput((double x, double y) residual, double v0, double v1)
    {
        (double x, double y) shortcut = Rms(residual);
        (double x, double y) post = (residual.x + 0.2 * v0, residual.y - 0.4 * v1);
        (double x, double y) shared = Rms(post);
        (double x, double y) expert = Rms((3.16 * Activate(0.07 * shortcut.x), 0));
        double x = post.x + 0.2 * expert.x;
        double y = post.y - 0.3 * Activate(0.4 * shared.y);
        (double x, double y) normalized = Rms((x, y));
        return (1.1 * normalized.x, 0.75 * normalized.y);
    }

    private static (double x, double y) Rms((double x, double y) pair)
    {
        double denominator = Math.Sqrt((pair.x * pair.x + pair.y * pair.y) / Width + 0.00001);
        return (pair.x / denominator, pair.y / denominator);
    }

    private static double Activate(double value) => Math.Pow(Math.Max(0, 16 * Math.Tanh(value / 16)), 2);

    private static float RoundBf16(double value)
    {
        uint bits = BitConverter.SingleToUInt32Bits((float)value);
        return BitConverter.UInt32BitsToSingle((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }

    private static void AssertClose(double expected, float actual) =>
        Assert.InRange(Math.Abs(expected - actual), 0, 5e-6);

    private static void WriteCheckpoint(string root)
    {
        File.WriteAllText(Path.Combine(root, "params.json"), Params);
        Dictionary<string, Tensor> weights = new()
        {
            ["mtp_norm_e.weight"] = Vector(Width, 1, (1, 1.25f)),
            ["mtp_norm_h.weight"] = Vector(Width, 1, (0, 1.5f)),
            ["mtp_linear.weight"] = Matrix(Width, 2 * Width, (0, 0, 1), (0, Width + 1, 0.1f),
                (1, 1, 1), (1, Width, 0.05f)),
            [Layer + "attention_norm.weight"] = Vector(Width, 1),
            [Layer + "attention.wq.weight"] = Matrix(2, Width, (0, 0, 1), (1, 1, 1)),
            [Layer + "attention.wk.weight"] = Matrix(2, Width, (0, 0, 1), (1, 1, 1)),
            [Layer + "attention.wv.weight"] = Matrix(2, Width, (0, 0, 0.1303f), (1, 1, 0.2401f)),
            [Layer + "attention.wo.weight"] = Matrix(Width, 2, (0, 0, 0.2f), (1, 1, -0.4f)),
            [Layer + "attention.indexer.q_input_norm.weight"] = Vector(Width, 0),
            [Layer + "attention.indexer.q_input_norm.bias"] = Vector(Width, 0, (0, 1)),
            [Layer + "attention.indexer.wq_b.weight"] = Matrix(2, Width, (0, 0, 1)),
            [Layer + "attention.indexer.wk.weight"] = Matrix(2, Width, (0, 0, 1), (1, 1, 1)),
            [Layer + "attention.indexer.k_norm.weight"] = Vector(2, 1),
            [Layer + "attention.indexer.k_norm.bias"] = Vector(2, 0),
            [Layer + "attention.indexer.weights_proj.weight"] = Matrix(1, Width, (0, 0, 1)),
            [Layer + "ffn_norm.weight"] = Vector(Width, 1),
            [Layer + "shortcut_moe_pre_norm.weight"] = Vector(Width, 1),
            [Layer + "gate.weight"] = Matrix(2, Width),
            [Layer + "router_biases"] = Vector(2, 0, (1, 1)),
            [Layer + "routed_expert_down_proj.weight"] = Matrix(Width, Width, (0, 0, 0.07f)),
            [Layer + "routed_expert_norm.weight"] = Vector(Width, 1),
            [Layer + "routed_expert_up_proj.weight"] = Matrix(Width, Width, (0, 0, 0.2f)),
            [Layer + "shared_experts.w1.weight"] = Matrix(Width, Width, (0, 1, 0.4f)),
            [Layer + "shared_experts.w2.weight"] = Matrix(Width, Width, (1, 0, -0.3f)),
            [Layer + "experts.1.w1.weight"] = Packed(Width, Width / 2, 0x02, 0),
            [Layer + "experts.1.w2.weight"] = Packed(Width, Width / 2, 0x02, 0),
            [Layer + "experts.1.w1.weight_scale"] = Packed(Width, 1, 127, 127),
            [Layer + "experts.1.w2.weight_scale"] = Packed(Width, 1, 127, 127),
            ["mtp_norm.weight"] = Vector(Width, 1, (0, 1.1f), (1, 0.75f)),
        };
        try
        {
            SafeTensorsWriter.Save(Path.Combine(root, "draft.safetensors"), weights);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values)
                tensor.Dispose();
        }
    }

    private static Tensor Matrix(int rows, int columns, params (int Row, int Column, float Value)[] values)
    {
        Tensor tensor = new(new TensorShape(rows, columns), DType.F32);
        Span<float> data = tensor.AsSpan<float>();
        data.Clear();
        foreach ((int row, int column, float value) in values)
            data[row * columns + column] = value;
        return tensor;
    }

    private static Tensor Vector(int width, float fill, params (int Index, float Value)[] overrides)
    {
        Tensor tensor = new(new TensorShape(width), DType.F32);
        Span<float> data = tensor.AsSpan<float>();
        data.Fill(fill);
        foreach ((int index, float value) in overrides)
            data[index] = value;
        return tensor;
    }

    private static Tensor Packed(int rows, int columns, byte first, byte fill)
    {
        Tensor tensor = new(new TensorShape(rows, columns), DType.U8);
        tensor.AsSpan<byte>().Fill(fill);
        tensor.AsSpan<byte>()[0] = first;
        return tensor;
    }
}
