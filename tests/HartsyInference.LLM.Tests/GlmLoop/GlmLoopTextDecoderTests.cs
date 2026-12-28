using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.GlmLoop;

/// <summary>A deterministic, four-layer GLM loop model against an independent PyTorch F32 reference.</summary>
public sealed class GlmLoopTextDecoderTests
{
    private const string Config = """
        {
          "model_type": "glm_loop",
          "text_config": {
            "model_type": "glm_loop_text", "num_hidden_layers": 4, "loop_prelude_layers": 1,
            "loop_layers": 2, "loop_cycles": 2, "loop_coda_layers": 1, "loop_swa_window": 2,
            "indexer_types": ["full", "full", "shared", "shared"],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2,
            "q_lora_rank": 4, "kv_lora_rank": 4, "qk_nope_head_dim": 2, "qk_rope_head_dim": 4,
            "v_head_dim": 4, "rms_norm_eps": 0.00001, "index_n_heads": 2, "index_head_dim": 4,
            "index_topk": 2, "max_position_embeddings": 64, "rope_interleave": true,
            "indexer_rope_interleave": true, "rope_parameters": {"rope_type": "default", "rope_theta": 10000},
            "first_k_dense_replace": 1, "vocab_size": 11, "intermediate_size": 8, "moe_intermediate_size": 8,
            "n_routed_experts": 3, "num_experts_per_tok": 2, "norm_topk_prob": true, "n_shared_experts": 1,
            "hidden_act": "silu", "n_group": 1, "topk_group": 1, "topk_method": "noaux_tc",
            "scoring_func": "sigmoid", "routed_scaling_factor": 2.5
          }
        }
        """;

    // PyTorch 2.6 CPU, direct expanded keys and values. Exact index scores used a dot product before the common
    // orthonormal rotation. The reference recomputed all layers and both cycles on a single four-token prefill.
    private static ReadOnlySpan<float> Expected =>
    [
        0.17008075f, 0.15669826f, 0.67167550f, -0.70517403f, -0.07491949f, -0.18901053f, 0.45000917f, 0.12893474f, -0.29549432f, -0.23799390f, -0.46267924f,
        0.85731125f, -0.25897640f, 0.64011812f, -0.34088990f, -0.33961093f, -0.70696503f, -0.17585891f, -0.19678128f, 0.59300077f, -0.50568807f, -0.13440019f,
        -0.16797744f, 0.39994404f, 0.62556690f, 0.29398555f, -0.55350292f, -0.31777647f, 0.09931669f, 0.68599755f, -0.27642852f, 0.11595767f, -0.12816638f,
        -0.44623944f, 0.57986104f, 0.36624455f, -0.28837314f, 0.23717938f, 0.05784908f, 0.32957357f, 0.37527829f, -1.07627773f, -0.32112166f, -0.23438457f,
    ];

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    public void LogitsMatchExpandedTorchAttentionWithBothIndexerAndMoeTopK(int chunk)
    {
        using JsonDocument json = JsonDocument.Parse(Config);
        GlmLoopTextConfig config = new(json.RootElement);
        using GlmLoopTextDecoder model = new(new CpuBackend(), config, new TinyWeights(), 4);
        int[] ids = [2, 1, 9, 5];
        for (int start = 0; start < ids.Length; start += chunk)
        {
            int count = Math.Min(chunk, ids.Length - start);
            using Tensor logits = model.Forward(ids.AsSpan(start, count));
            Assert.Equal(start + count, model.Length);
            Check(logits, start, count);
        }
        Assert.Throws<ArgumentException>(() => model.Forward([0]));
        model.Reset();
        Assert.Throws<OperationCanceledException>(() => model.Forward([1], new CancellationToken(true)));
        Assert.Equal(0, model.Length);
        using Tensor again = model.Forward(ids);
        Check(again, 0, 4);
    }

    [Theory]
    [InlineData("silu", "gelu")]
    [InlineData("default", "yarn")]
    [InlineData("sigmoid", "softmax")]
    [InlineData("dense", "sparse")]
    public void UnsupportedVariantsFailBeforeWeightsAreRead(string from, string to)
    {
        using JsonDocument json = JsonDocument.Parse(Config.Replace($"\"{from}\"", $"\"{to}\"", StringComparison.Ordinal));
        Assert.Throws<InvalidDataException>(() => new GlmLoopTextConfig(json.RootElement));
    }

    private static void Check(Tensor logits, int start, int count)
    {
        Assert.Equal(new TensorShape(count, 11), logits.Shape);
        ReadOnlySpan<float> actual = logits.AsReadOnlySpan<float>();
        for (int i = 0; i < actual.Length; i++)
        {
            float expected = Expected[start * 11 + i];
            Assert.True(Math.Abs(expected - actual[i]) <= 0.00001f, $"Logit {start * 11 + i}: expected {expected}, got {actual[i]}.");
        }
    }

    private sealed class TinyWeights : IModelWeightSource
    {
        public IEnumerable<string> Names => throw new NotSupportedException();

        public Tensor Read(string name)
        {
            if (name.Contains(".indexer.", StringComparison.Ordinal)
                && !name.Contains(".layers.0.", StringComparison.Ordinal) && !name.Contains(".layers.1.", StringComparison.Ordinal))
                throw new KeyNotFoundException(name);
            Tensor tensor = new(Shape(name), DType.F32);
            int seed = 0;
            foreach (char c in name) seed = (seed * 31 + c) % 65521;
            float shift = name.EndsWith("norm.weight", StringComparison.Ordinal) ? 1f : 0f;
            Span<float> data = tensor.AsSpan<float>();
            for (int i = 0; i < data.Length; i++)
            {
                seed = (seed * 25173 + 13849) % 65536;
                data[i] = (seed - 32768) / 131072f + shift;
            }
            return tensor;
        }

        private static TensorShape Shape(string name)
        {
            if (name.StartsWith("loop_region_gate_1_", StringComparison.Ordinal))
                return name.EndsWith(".bias", StringComparison.Ordinal) ? new(1) : new(1, 8);
            if (name is "model.language_model.embed_tokens.weight" or "lm_head.weight") return new(11, 8);
            if (name.EndsWith(".gate.weight", StringComparison.Ordinal)) return new(3, 8);
            if (name.EndsWith(".gate.e_score_correction_bias", StringComparison.Ordinal)) return new(3);
            if (name.Contains(".indexer.", StringComparison.Ordinal))
            {
                if (name.Contains(".k_norm.", StringComparison.Ordinal)) return new(4);
                if (name.Contains(".weights_proj.", StringComparison.Ordinal)) return new(2, 8);
                return name.Contains(".wq_b.", StringComparison.Ordinal) ? new(8, 4) : new(4, 8);
            }
            if (name.EndsWith("norm.weight", StringComparison.Ordinal))
                return name.Contains(".self_attn.", StringComparison.Ordinal) ? new(4) : new(8);
            if (name.EndsWith(".q_a_proj.weight", StringComparison.Ordinal)) return new(4, 8);
            if (name.EndsWith(".q_b_proj.weight", StringComparison.Ordinal) || name.EndsWith(".kv_b_proj.weight", StringComparison.Ordinal))
                return new(12, 4);
            return new(8, 8);
        }
    }
}
