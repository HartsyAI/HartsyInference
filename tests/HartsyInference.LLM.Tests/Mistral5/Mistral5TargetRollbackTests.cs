using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;

namespace HartsyInference.LLM.Tests.Mistral5;

public sealed class Mistral5TargetRollbackTests
{
    private const int Width = 32;
    private const int Vocabulary = 7;
    private const int SnapshotBytes = 128;
    private const string Params = """
        {
          "dim": 32, "hidden_dim": 32, "vocab_size": 7,
          "max_position_embeddings": 12, "n_layers": 2,
          "n_heads": 1, "n_kv_heads": 1, "head_dim": 2, "norm_eps": 0.00001,
          "layer_naming_convention": "megatron", "nope": "nope",
          "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16,
          "hybrid_layer_pattern": "M*",
          "dsa": {"n_heads": 1, "head_dim": 2, "topk": 3, "sharing": "off,full", "fp8_indexer": false},
          "gdp": {
            "n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 2, "v_head_dim": 2,
            "conv_kernel_size": 3, "num_householder": 3, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": null}
          },
          "moe": {
            "num_experts": 2, "num_experts_per_tok": 1, "expert_hidden_dim": 32, "expert_latent_dim": 32,
            "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID", "experts_fake_quant": "mxfp4",
            "router_bias_space": "logit"
          },
          "residual": {"wide_residual": {"num_residuals": 2, "retention": {"max_forget": 0.1}}},
          "mtp": {
            "n_layers": 1, "depth": 3, "target_activation_layers": "-1", "nope": "nope",
            "norm_strategy": "megatron", "is_moe": true, "shortcut_moe": true,
            "dsa": {"n_heads": 1, "head_dim": 2, "topk": 1, "fp8_indexer": false, "fp8_kv_cache": false}
          }
        }
        """;

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void EveryAcceptedPrefixAndCancellationContinueAsEager()
    {
        string root = Directory.CreateTempSubdirectory("mistral5-rollback-").FullName;
        try
        {
            string weights = WriteCheckpoint(root);
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(weights);
            using CpuBackend backend = new();
            int linearsUntilFault = 0;
            IBackend faultable = ForwardingBackend.Create(backend, (_, _, _, _) =>
            {
                if (linearsUntilFault > 0 && --linearsUntilFault == 0)
                    throw new InvalidOperationException("Injected failure after the GDP block advanced.");
                return false;
            });
            using Mistral5TextDecoder decoder = new(faultable, checkpoint, 12, 4, long.MaxValue);
            using Mistral5TextDecoder eager = new(backend, checkpoint, 12, 4, long.MaxValue);
            int[] prefix = [0, 1, 2];
            int[] proposed = [3, 4, 5, 6];
            int[] replacement = [2, 0, 1];

            for (int keep = 0; keep <= proposed.Length; keep++)
            {
                decoder.Reset();
                using Tensor original = decoder.Forward(prefix);
                eager.Reset();
                using Tensor originalEager = eager.Forward(prefix);
                using Tensor allHidden = eager.Append(proposed, project: false, default);
                using Tensor allProposals = new(new TensorShape(proposed.Length, Vocabulary), DType.F32);
                eager.Project(allProposals, allHidden, default);

                Assert.Equal(keep, decoder.AppendProvisional(proposed, (logits, hidden) =>
                {
                    Assert.Equal(prefix.Length, decoder.Length);
                    AssertRows(allProposals, logits);
                    AssertRows(allHidden, hidden);
                    return keep;
                }, SnapshotBytes * proposed.Length));
                Assert.Equal(prefix.Length + keep, decoder.Length);

                eager.Reset();
                using Tensor repeatedPrefix = eager.Forward(prefix);
                if (keep > 0)
                {
                    using Tensor kept = eager.Forward(proposed.AsSpan(0, keep));
                }
                using Tensor expected = eager.Forward(replacement);
                using Tensor actual = decoder.Forward(replacement);
                AssertRows(expected, actual);
            }

            decoder.Reset();
            eager.Reset();
            using Tensor baseResult = decoder.Forward(prefix);
            using Tensor eagerBase = eager.Forward(prefix);
            Assert.Throws<InvalidOperationException>(() => decoder.AppendProvisional(proposed, (_, _) => 0,
                SnapshotBytes * proposed.Length - 1));
            using CancellationTokenSource cancelled = new();
            Assert.Throws<OperationCanceledException>(() => decoder.AppendProvisional(proposed, (_, _) =>
            {
                cancelled.Cancel();
                return 2;
            }, SnapshotBytes * proposed.Length, cancelled.Token));

            // The first sparse projection follows the seven GDP projections.
            linearsUntilFault = 8;
            InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
                decoder.AppendProvisional(proposed, (_, _) => 0, SnapshotBytes * proposed.Length));
            Assert.Equal("Injected failure after the GDP block advanced.", failure.Message);
            Assert.Equal(prefix.Length, decoder.Length);
            using Tensor afterCancel = decoder.Forward(replacement);
            using Tensor expectedAfterCancel = eager.Forward(replacement);
            AssertRows(expectedAfterCancel, afterCancel);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [Trait("Category", "SyntheticSmoke")]
    [InlineData(0, 4, -1, 1)]
    [InlineData(1, 4, -1, 2)]
    [InlineData(2, 4, -1, 3)]
    [InlineData(3, 4, -1, 4)]
    [InlineData(3, 1, -1, 1)]
    [InlineData(0, 4, 1, 1)]
    [InlineData(3, 4, 2, 2)]
    [InlineData(3, 4, 4, 4)]
    public void GreedyRoundCommitsOnlyVerifiedInputs(int matches, int remaining, int stop, int count)
    {
        string root = Directory.CreateTempSubdirectory("mistral5-mtp-commit-").FullName;
        try
        {
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(WriteCheckpoint(root, includeDraft: true));
            using CpuBackend backend = new();
            using Tensor embedding = checkpoint.GetTensor("tok_embeddings.weight");
            using Tensor head = checkpoint.GetTensor("output.weight");
            using CancellationTokenSource cancellation = new();
            bool interrupt = false;
            int proposals = 0;
            // Intercept just the heads. Both recurrent and attention blocks run on the actual fixture.
            IBackend draftBackend = ForwardingBackend.Create(backend, (output, _, weight, _) =>
            {
                if (weight.Shape != head.Shape)
                {
                    if (interrupt && proposals == 3)
                        cancellation.Cancel();
                    return false;
                }
                output.AsSpan<float>().Clear();
                proposals++;
                output.AsSpan<float>()[proposals <= matches ? proposals : 6] = 1;
                return true;
            });
            IBackend targetBackend = ForwardingBackend.Create(backend, (output, _, weight, _) =>
            {
                if (weight.Shape != head.Shape)
                    return false;
                Span<float> scores = output.AsSpan<float>();
                scores.Clear();
                for (int row = 0; row < scores.Length / Vocabulary; row++)
                    scores[row * Vocabulary + row + 1] = 1;
                return true;
            });
            using Mistral5TextDecoder target = new(targetBackend, checkpoint, 12, 4, long.MaxValue);
            using Mistral5TextDecoder eager = new(backend, checkpoint, 12, 4, long.MaxValue);
            using Mistral5DraftDecoder draft = new(draftBackend, checkpoint, embedding, head, 12);
            using Mistral5DraftDecoder teacher = new(backend, checkpoint, embedding, head, 12);
            using Tensor hidden = target.Append([0], project: false, default);
            using Tensor original = eager.Append([0], project: false, default);
            HashSet<int> stops = stop < 0 ? [] : [stop];
            if (count == 4 && stop == -1)
            {
                Assert.Throws<InvalidOperationException>(() => draft.GreedyRound(target, hidden, 5, remaining, stops, 0));
                proposals = 0;
                interrupt = true;
                Assert.Throws<OperationCanceledException>(() =>
                    draft.GreedyRound(target, hidden, 5, remaining, stops, 4 * SnapshotBytes, cancellation.Token));
                Assert.Equal(1, target.Length);
                Assert.Equal(0, draft.Length);
                AssertRows(original, hidden);
                proposals = 0;
                interrupt = false;
            }

            int[] emitted = draft.GreedyRound(target, hidden, 5, remaining, stops, 4 * SnapshotBytes);
            Assert.Equal(Enumerable.Range(1, count), emitted);
            Assert.Equal(count + 1, target.Length);
            Assert.Equal(count, draft.Length);
            if (remaining == 1)
                Assert.Equal(0, proposals);

            int[] inputs = [5, 1, 2, 3];
            using Tensor expected = eager.Append(inputs.AsSpan(0, count), project: false, default);
            using Tensor last = expected.SliceRows(count - 1, 1);
            AssertRows(last, hidden);
            using Tensor first = teacher.Append([5], original);
            if (count > 1)
            {
                using Tensor prefix = expected.SliceRows(0, count - 1);
                using Tensor rest = teacher.Append(inputs.AsSpan(1, count - 1), prefix);
            }
            using Tensor expectedNext = teacher.Append([emitted[^1]], last);
            using Tensor actualNext = draft.Append([emitted[^1]], hidden);
            AssertRows(expectedNext, actualNext);
            using Tensor eagerTail = eager.Append([emitted[^1]], project: false, default);
            using Tensor actualTail = target.Append([emitted[^1]], project: false, default);
            AssertRows(eagerTail, actualTail);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static void AssertRows(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> left = expected.AsReadOnlySpan<float>(), right = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < left.Length; i++)
            Assert.InRange(MathF.Abs(left[i] - right[i]), 0, 2e-5f);
    }

    internal static string WriteCheckpoint(string root, bool includeDraft = false)
    {
        File.WriteAllText(Path.Combine(root, "params.json"), Params);
        const string delta = "layers.0.attention.";
        const string sparse = "layers.1.attention.";
        Dictionary<string, Tensor> tensors = new()
        {
            ["tok_embeddings.weight"] = Pattern(new TensorShape(Vocabulary, Width), 1),
            ["output.weight"] = Pattern(new TensorShape(Vocabulary, Width), 2),
            ["norm.weight"] = Vector(Width, 1f),
            ["wide_residual_readout.read_logit"] = Vector(2, 0f),
            ["layers.0.attention_norm.weight"] = Vector(Width, 1f),
            ["layers.1.attention_norm.weight"] = Vector(Width, 1f),
            [delta + "wq.weight"] = Pattern(new TensorShape(2, Width), 3),
            [delta + "wk.weight"] = Pattern(new TensorShape(6, Width), 4),
            [delta + "wv.weight"] = Pattern(new TensorShape(6, Width), 5),
            [delta + "wo_gate.weight"] = Pattern(new TensorShape(2, Width), 6),
            [delta + "wo.weight"] = Pattern(new TensorShape(Width, 2), 7),
            [delta + "w_decay.weight"] = Pattern(new TensorShape(1, Width), 8),
            [delta + "w_beta.weight"] = Pattern(new TensorShape(3, Width), 9),
            [delta + "q_conv1d.weight"] = Pattern(new TensorShape(2, 3), 10),
            [delta + "k_conv1d.weight"] = Pattern(new TensorShape(6, 3), 11),
            [delta + "v_conv1d.weight"] = Pattern(new TensorShape(6, 3), 12),
            [delta + "o_norm.weight"] = Vector(2, 1f),
            [delta + "decay.dt_bias"] = Vector(1, -0.3f),
            [delta + "decay.A_log"] = Vector(1, -0.2f),
            [sparse + "wq.weight"] = Pattern(new TensorShape(2, Width), 13),
            [sparse + "wk.weight"] = Pattern(new TensorShape(2, Width), 14),
            [sparse + "wv.weight"] = Pattern(new TensorShape(2, Width), 15),
            [sparse + "wo.weight"] = Pattern(new TensorShape(Width, 2), 16),
            [sparse + "indexer.wq_b.weight"] = Pattern(new TensorShape(2, Width), 17),
            [sparse + "indexer.wk.weight"] = Pattern(new TensorShape(2, Width), 18),
            [sparse + "indexer.weights_proj.weight"] = Pattern(new TensorShape(1, Width), 19),
            [sparse + "indexer.q_input_norm.weight"] = Vector(Width, 1f),
            [sparse + "indexer.q_input_norm.bias"] = Vector(Width, 0f),
            [sparse + "indexer.k_norm.weight"] = Vector(2, 1f),
            [sparse + "indexer.k_norm.bias"] = Vector(2, 0f),
        };
        foreach (string layer in new[] { "layers.0.attention_connection.", "layers.1.attention_connection." })
        {
            tensors.Add(layer + "reader.read_logit", Vector(2, 0f));
            tensors.Add(layer + "writer.write_logit", Vector(2, 0f));
            tensors.Add(layer + "writer.discount.retention_logit", Vector(2, 0f));
        }
        if (includeDraft)
            Mistral5DraftDecoderTests.AddDraftWeights(tensors);
        string path = Path.Combine(root, "target.safetensors");
        try
        {
            SafeTensorsWriter.Save(path, tensors);
            return path;
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values)
                tensor.Dispose();
        }
    }

    private static Tensor Pattern(TensorShape shape, int seed)
    {
        Tensor tensor = new(shape, DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
            values[i] = ((i * (seed + 3) + i * i + 11 * seed) % 37 - 18) * 0.04f;
        return tensor;
    }

    private static Tensor Vector(int size, float value)
    {
        Tensor tensor = new(new TensorShape(size), DType.F32);
        tensor.AsSpan<float>().Fill(value);
        return tensor;
    }
}
