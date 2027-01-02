using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer.Quant;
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

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [Trait("Category", "SyntheticSmoke")]
    public void EveryAcceptedPrefixAndCancellationContinueAsEager(bool mapped, bool routed)
    {
        string root = Directory.CreateTempSubdirectory("mistral5-rollback-").FullName;
        try
        {
            string weights = WriteCheckpoint(root, routed: routed);
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(weights);
            checkpoint.MapDenseProjections = mapped;
            using Mistral5Checkpoint widened = Mistral5Checkpoint.Open(weights);
            using CpuBackend backend = new();
            int linearsUntilFault = 0;
            IBackend faultable = ForwardingBackend.Create(backend, (_, _, _, _) =>
            {
                if (linearsUntilFault > 0 && --linearsUntilFault == 0)
                    throw new InvalidOperationException("Injected failure after the GDP block advanced.");
                return false;
            });
            using Mistral5TextDecoder decoder = new(faultable, checkpoint, 12, 4, checkpoint.EstimateHostBytes(12, 4));
            using Mistral5TextDecoder eager = new(backend, widened, 12, 4, long.MaxValue);
            PackedMxfp4Expert? window = CheckWindow(decoder, routed && mapped);
            CheckWindow(eager, false);
            int[] prefix = [0, 1, 2];
            int[] proposed = routed ? [3, 4, 6, 5] : [3, 4, 5, 6];
            int[] replacement = routed ? [2, 1, 0] : [2, 0, 1];

            for (int keep = 0; keep <= proposed.Length; keep++)
            {
                decoder.Reset();
                using Tensor original = decoder.Forward(prefix);
                eager.Reset();
                using Tensor originalEager = eager.Forward(prefix);
                AssertRows(originalEager, original);
                AssertRoute(window, 0);
                using Tensor allHidden = eager.Append(proposed, project: false, default);
                using Tensor allProposals = new(new TensorShape(proposed.Length, Vocabulary), DType.F32);
                eager.Project(allProposals, allHidden, default);

                Assert.Equal(keep, decoder.AppendProvisional(proposed, (logits, hidden) =>
                {
                    Assert.Equal(prefix.Length, decoder.Length);
                    AssertRows(allProposals, logits);
                    AssertRows(allHidden, hidden);
                    AssertRoute(window, 1);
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
                AssertRoute(window, 0);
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

            // The sparse projection or shortcut gate follows the seven GDP projections.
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
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [Trait("Category", "SyntheticSmoke")]
    public void CancelledGreedyRoundPreservesPopulatedCachesAndRetriesExactly(bool mapped, bool routed)
    {
        string root = Directory.CreateTempSubdirectory("mistral5-mtp-retry-").FullName;
        try
        {
            string weights = WriteCheckpoint(root, includeDraft: true, routed: routed);
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(weights);
            checkpoint.MapDenseProjections = mapped;
            using Mistral5Checkpoint widened = Mistral5Checkpoint.Open(weights);
            using CpuBackend backend = new();
            using Tensor embedding = checkpoint.GetTensor("tok_embeddings.weight");
            using Tensor head = checkpoint.GetTensor("output.weight");
            using CancellationTokenSource cancellation = new();
            // Interrupt the first verification after both target mixers have advanced and before selection.
            IBackend interrupted = ForwardingBackend.Create(backend, (output, input, weight, bias) =>
            {
                if (weight.Shape != head.Shape || cancellation.IsCancellationRequested)
                    return false;
                Assert.Equal(4L, output.Shape[0]);
                backend.Linear(output, input, weight, bias);
                cancellation.Cancel();
                return true;
            });
            using Mistral5TextDecoder target = new(interrupted, checkpoint, 12, 4, checkpoint.EstimateHostBytes(12, 4));
            using Mistral5TextDecoder eager = new(backend, widened, 12, 4, long.MaxValue);
            PackedMxfp4Expert? window = CheckWindow(target, routed && mapped);
            using Mistral5DraftDecoder draft = new(backend, checkpoint, embedding, head, 12);
            using Mistral5DraftDecoder teacher = new(backend, checkpoint, embedding, head, 12);
            using Tensor prompt = target.Append([0, 1, 2], project: false, default);
            using Tensor reference = eager.Append([0, 1, 2], project: false, default);
            AssertExact(reference, prompt);
            AssertRoute(window, 0);
            using Tensor prefix = prompt.SliceRows(0, 2);
            using Tensor referencePrefix = reference.SliceRows(0, 2);
            using Tensor seed = draft.Append([1, 2], prefix);
            using Tensor teacherSeed = teacher.Append([1, 2], referencePrefix);
            AssertExact(teacherSeed, seed);
            using Tensor hidden = prompt.SliceRows(2, 1);
            using Tensor expectedHidden = reference.SliceRows(2, 1);
            using Tensor logits = new(new TensorShape(1, Vocabulary), DType.F32);
            eager.Project(logits, expectedHidden, default);
            int pending = SamplerMath.ArgMax(logits.AsReadOnlySpan<float>());
            HashSet<int> stops = [];

            OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
                draft.GreedyRound(target, hidden, pending, 4, stops, 4 * SnapshotBytes, cancellation.Token));
            Assert.Equal(cancellation.Token, error.CancellationToken);
            Assert.Equal(3, target.Length);
            Assert.Equal(2, draft.Length);
            AssertExact(expectedHidden, hidden);

            int[] retry = draft.GreedyRound(target, hidden, pending, 4, stops, 4 * SnapshotBytes);
            Assert.InRange(retry.Length, 1, 4);
            foreach (int token in retry)
            {
                using Tensor forced = teacher.Append([pending], expectedHidden);
                using Tensor next = eager.Append([pending], project: false, default);
                next.AsReadOnlySpan<float>().CopyTo(expectedHidden.AsSpan<float>());
                eager.Project(logits, expectedHidden, default);
                pending = SamplerMath.ArgMax(logits.AsReadOnlySpan<float>());
                Assert.Equal(pending, token);
            }
            Assert.Equal(eager.Length, target.Length);
            Assert.Equal(teacher.Length, draft.Length);
            AssertExact(expectedHidden, hidden);
            using Tensor teacherNext = teacher.Append([pending], expectedHidden);
            using Tensor draftNext = draft.Append([pending], hidden);
            AssertExact(teacherNext, draftNext);
            using Tensor eagerNext = eager.Append([pending], project: false, default);
            using Tensor targetNext = target.Append([pending], project: false, default);
            AssertExact(eagerNext, targetNext);
            AssertRoute(window, pending % 2);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }

        static void AssertExact(Tensor expected, Tensor actual)
        {
            Assert.Equal(expected.Shape, actual.Shape);
            Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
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

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [Trait("Category", "SyntheticSmoke")]
    public void ImagePrefixSurvivesPartialDraftRollback(bool mapped, bool routed)
    {
        string root = Directory.CreateTempSubdirectory("mistral5-image-rollback-").FullName;
        try
        {
            string weights = WriteCheckpoint(root, routed: routed);
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(weights);
            checkpoint.MapDenseProjections = mapped;
            using Mistral5Checkpoint widened = Mistral5Checkpoint.Open(weights);
            using CpuBackend backend = new();
            using Mistral5TextDecoder decoder = new(backend, checkpoint, 12, 4, checkpoint.EstimateHostBytes(12, 4));
            using Mistral5TextDecoder eager = new(backend, widened, 12, 4, long.MaxValue);
            PackedMxfp4Expert? window = CheckWindow(decoder, routed && mapped);
            using Tensor embedding = checkpoint.GetTensor("tok_embeddings.weight");
            using Tensor patch = embedding.SliceRows(6, 1);
            Mistral5ImageRows image = new([1], patch);
            using Tensor start = decoder.Append([0], true, default, image);
            using Tensor referenceStart = eager.Forward([0]);
            AssertRows(referenceStart, start);
            using Tensor actualPrefix = decoder.Append([1, 2], true, default, image);
            using Tensor expectedPrefix = eager.Forward([6, 2]);
            AssertRows(expectedPrefix, actualPrefix);
            AssertRoute(window, 0);
            using Mistral5TextDecoder textOnly = new(backend, checkpoint, 12, 4, long.MaxValue);
            using Tensor textStart = textOnly.Forward([0]);
            using Tensor unpatched = textOnly.Forward([1, 2]);
            Assert.Contains(Enumerable.Range(0, Vocabulary), i =>
                MathF.Abs(unpatched.AsReadOnlySpan<float>()[i] - actualPrefix.AsReadOnlySpan<float>()[i]) > 2e-5f);
            using CancellationTokenSource interruption = new();
            OperationCanceledException cancelled = Assert.Throws<OperationCanceledException>(() =>
                decoder.AppendProvisional([3, 4], (_, _) =>
                {
                    interruption.Cancel();
                    return 1;
                }, 2 * SnapshotBytes, interruption.Token));
            Assert.Equal(interruption.Token, cancelled.CancellationToken);
            Assert.Equal(3, decoder.Length);
            Assert.Equal(1, decoder.AppendProvisional([3, 4], (_, _) => 1, 2 * SnapshotBytes));
            using Tensor accepted = eager.Forward([3]);
            using Tensor expected = eager.Forward([5]);
            using Tensor actual = decoder.Forward([5]);
            AssertRoute(window, 1);
            AssertRows(expected, actual);
            Assert.Equal(eager.Length, decoder.Length);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // Inspect the live decoder, since the policy flag alone cannot show that the target staged a route.
    private static PackedMxfp4Expert? CheckWindow(Mistral5TextDecoder decoder, bool expected)
    {
        const BindingFlags Flags = BindingFlags.Instance | BindingFlags.NonPublic;
        object? value = typeof(Mistral5TextDecoder).GetField("_expertWindow", Flags)!.GetValue(decoder);
        if (!expected)
        {
            Assert.Null(value);
            return null;
        }
        Mistral5ExpertWindow window = Assert.IsType<Mistral5ExpertWindow>(value);
        return Assert.IsType<PackedMxfp4Expert>(typeof(Mistral5ExpertWindow).GetField("_expert", Flags)!.GetValue(window));
    }

    private static void AssertRoute(PackedMxfp4Expert? window, int route)
    {
        if (window is null) return;
        Assert.Equal((byte)(route == 0 ? 0x02 : 0x0a), window.Up.Packed.AsReadOnlySpan<byte>()[0]);
        Assert.Equal((byte)(route == 0 ? 0x03 : 0x0b), window.Down.Packed.AsReadOnlySpan<byte>()[0]);
        Assert.Equal((byte)(127 - route), window.Up.Recipe.Scale!.AsReadOnlySpan<byte>()[0]);
        Assert.Equal((byte)(126 - route), window.Down.Recipe.Scale!.AsReadOnlySpan<byte>()[0]);
    }

    private static void AssertRows(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> left = expected.AsReadOnlySpan<float>(), right = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < left.Length; i++)
            Assert.InRange(MathF.Abs(left[i] - right[i]), 0, 2e-5f);
    }

    internal static string WriteCheckpoint(string root, bool includeDraft = false, bool routed = false)
    {
        // The E slot shares layer 0's weights. Keep sparse attention after it to test both cache types.
        string parameters = routed ? Params.Replace("\"n_layers\": 2", "\"n_layers\": 3", StringComparison.Ordinal)
            .Replace("M*", "ME*", StringComparison.Ordinal).Replace("off,full", "off,off,full", StringComparison.Ordinal) : Params;
        File.WriteAllText(Path.Combine(root, "params.json"), parameters);
        const string delta = "layers.0.attention.";
        string sparseLayer = routed ? "layers.2." : "layers.1.";
        string sparse = sparseLayer + "attention.";
        Dictionary<string, Tensor> tensors = new()
        {
            ["tok_embeddings.weight"] = Pattern(new TensorShape(Vocabulary, Width), 1),
            ["output.weight"] = Pattern(new TensorShape(Vocabulary, Width), 2),
            ["norm.weight"] = Vector(Width, 1f),
            ["wide_residual_readout.read_logit"] = Vector(2, 0f),
            ["layers.0.attention_norm.weight"] = Vector(Width, 1f),
            [sparseLayer + "attention_norm.weight"] = Vector(Width, 1f),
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
        string path = Path.Combine(root, "target.safetensors");
        try
        {
            AddConnection("layers.0.attention_connection.");
            AddConnection(sparseLayer + "attention_connection.");
            if (routed)
            {
                AddConnection("layers.0.ffn_connection.");
                AddTargetExperts(tensors);
            }
            if (includeDraft)
                Mistral5DraftDecoderTests.AddDraftWeights(tensors);
            SafeTensorsWriter.Save(path, tensors);
            return path;
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values)
                tensor.Dispose();
        }

        void AddConnection(string layer)
        {
            tensors.Add(layer + "reader.read_logit", Vector(2, 0f));
            tensors.Add(layer + "writer.write_logit", Vector(2, 0f));
            tensors.Add(layer + "writer.discount.retention_logit", Vector(2, 0f));
        }
    }

    private static void AddTargetExperts(Dictionary<string, Tensor> tensors)
    {
        // The shortcut sees the original embedding before GDP. Its first coordinate fixes the route.
        Span<float> embedding = tensors["tok_embeddings.weight"].AsSpan<float>();
        for (int token = 0; token < Vocabulary; token++)
            embedding[token * Width] = token % 2 == 0 ? 1f : -1f;
        const string Layer = "layers.0.";
        tensors.Add(Layer + "ffn_norm.weight", Vector(Width, 1f));
        tensors.Add(Layer + "shortcut_moe_reader.read_logit", Vector(2, 0f));
        tensors.Add(Layer + "shortcut_moe_pre_norm.weight", Vector(Width, 1f));
        tensors.Add(Layer + "router_biases", Vector(2, 0f));
        tensors.Add(Layer + "routed_expert_norm.weight", Vector(Width, 1f));
        Matrix("gate", 2, 2f).AsSpan<float>()[Width] = -2f;
        Matrix("routed_expert_down_proj", Width, 1f);
        Matrix("routed_expert_up_proj", Width, 0.125f);
        Matrix("shared_experts.w1", Width, 0f);
        Matrix("shared_experts.w2", Width, 0f);
        Packed("experts.0.w1", 0x02, 127);
        Packed("experts.0.w2", 0x03, 126);
        Packed("experts.1.w1", 0x0a, 126);
        Packed("experts.1.w2", 0x0b, 125);

        Tensor Matrix(string name, int rows, float first)
        {
            Tensor weight = new(new TensorShape(rows, Width), DType.F32);
            tensors.Add(Layer + name + ".weight", weight);
            weight.AsSpan<float>().Clear();
            weight.AsSpan<float>()[0] = first;
            return weight;
        }

        void Packed(string name, byte first, byte exponent)
        {
            Tensor weight = new(new TensorShape(Width, Width / 2), DType.U8);
            tensors.Add(Layer + name + ".weight", weight);
            weight.AsSpan<byte>().Clear();
            weight.AsSpan<byte>()[0] = first;
            Tensor scale = new(new TensorShape(Width, 1), DType.U8);
            tensors.Add(Layer + name + ".weight_scale", scale);
            scale.AsSpan<byte>().Fill(exponent);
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
