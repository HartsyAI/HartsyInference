using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.LLM.Tests.Ling33Flash;

/// <summary>A tiny dense KDA, expert KDA and sparse MLA stack. The small pool budget forces key selection.</summary>
public sealed class TextDecoderTests
{
    private const string Config = """
        {
          "model_type":"bailing_moe_v3_vl",
          "text_config":{
            "model_type":"bailing_hybrid", "layer_group_size":[1,1,0], "num_hidden_layers":3,
            "first_k_dense_replace":1, "hidden_size":8, "intermediate_size":16, "vocab_size":2051,
            "num_attention_heads":2, "head_dim":4, "short_conv_kernel_size":4, "hidden_act":"silu",
            "no_kda_lora":true, "kda_safe_gate":true, "kda_lower_bound":-5.0, "rms_norm_eps":1e-6,
            "max_position_embeddings":16, "rope_theta":20000000, "rope_interleave":true, "indexer_rope_interleave":true,
            "index_weighted_pooling":true, "index_k_norm_type":"LayerNorm", "gated_attention_proj_granularity_type":"head_wise",
            "q_lora_rank":4, "kv_lora_rank":4, "qk_nope_head_dim":4, "qk_rope_head_dim":2, "v_head_dim":4,
            "index_head_dim":4, "index_n_heads":2, "index_compress_ratio":2, "index_topk":2, "index_k_norm_eps":1e-6,
            "score_function":"sigmoid", "norm_topk_prob":true, "num_shared_experts":1, "num_experts":4,
            "num_experts_per_tok":2, "n_group":2, "topk_group":1, "routed_scaling_factor":2.5,
            "moe_intermediate_size":4, "moe_shared_expert_intermediate_size":4,
            "expert_swiglu_limit_list":[0,0,2], "share_expert_swiglu_limit_list":[0,0,2]
          }
        }
        """;

    [Fact]
    public void HybridSequenceDecodesAndResetsWithoutLosingTheIncompletePool()
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string file = Path.Combine(root.FullName, "model.safetensors");
        try
        {
            WriteCheckpoint(file);
            using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([file]);
            using CpuBackend backend = new();
            using JsonDocument config = JsonDocument.Parse(Config);
            using Ling33FlashTextDecoder decoder = new(backend, checkpoint, config.RootElement, 8);
            int[] prompt = [7, 4, 1, 12, 8, 10, 13, 2];
            float[] expected = decoder.Forward(prompt);
            Assert.Equal(2051, expected.Length);

            using IHostReferenceTextModel model = new Ling33FlashTextModel(backend, HfQuantCheckpoint.OpenFiles([file]),
                config.RootElement, new CharTokenizer(), new RawCompletionTemplate(), maxTokens: 8);
            StreamedDecodeChecks.CheckUnretainedAndRetainedGeneration(model);
            using ISequenceState state = model.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 8 });
            using Tensor prefill = model.Generation.Prefill(new PrefillChunk(prompt.AsMemory(0, 7), 0), state);
            using Tensor projected = model.Generation.ProjectLogits(prefill, 7);
            Assert.Equal(7 * 2051, projected.ElementCount);
            using Tensor last = model.Generation.DecodeBatch([prompt[^1]], [state]);
            using Tensor logits = model.Generation.ProjectLogits(last, 1);
            for (int i = 0; i < expected.Length; i++)
                Assert.InRange(MathF.Abs(expected[i] - logits.AsReadOnlySpan<float>()[i]), 0, 1e-5f);
            Assert.True(expected.Max() > expected.Min());
            Assert.Throws<ArgumentException>(() => decoder.Forward([0]));
            decoder.Reset();
            float[] first = decoder.Forward(prompt.AsSpan(0, 3));
            Assert.NotEqual(first, expected);
            Assert.Throws<ArgumentOutOfRangeException>(() => decoder.Forward([2051]));
            Assert.Equal(3, decoder.Length);
            decoder.Forward(prompt.AsSpan(3, 4));
            float[] cached = decoder.Forward(prompt.AsSpan(7));
            Assert.Equal(prompt.Length, decoder.Length);
            for (int i = 0; i < cached.Length; i++)
                Assert.InRange(MathF.Abs(expected[i] - cached[i]), 0, 1e-5f);
        }
        finally
        {
            File.Delete(file);
            root.Delete();
        }
    }

    [Theory]
    [InlineData("prefill")]
    [InlineData("projection")]
    [InlineData("decode")]
    [InlineData("replay")]
    public void StreamedCancellationStopsBeforeTheNextLayerOrHeadTile(string phase)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string file = Path.Combine(root.FullName, "model.safetensors");
        try
        {
            // Two dense KDA layers, then a 2048-row head tile and a three-row tail.
            WriteCheckpoint(file, densePair: true);
            using JsonDocument config = JsonDocument.Parse(Config
                .Replace("[1,1,0]", "[1,1]", StringComparison.Ordinal)
                .Replace("\"num_hidden_layers\":3", "\"num_hidden_layers\":2", StringComparison.Ordinal)
                .Replace("\"first_k_dense_replace\":1", "\"first_k_dense_replace\":2", StringComparison.Ordinal));
            using CpuBackend cpu = new();
            IBackend backend = DispatchProxy.Create<IBackend, ProjectionProbe>();
            ProjectionProbe probe = (ProjectionProbe)backend;
            probe.Cpu = cpu;
            using Ling33FlashTextModel model = new(backend, HfQuantCheckpoint.OpenFiles([file]), config.RootElement,
                new CharTokenizer(), new RawCompletionTemplate(), maxTokens: 8);
            TextGenerationPipeline pipeline = new(model, model.Tokenizer, model.Template);
            using RetainedSequence reuse = new();
            GenerationRequest request = new() { RawTokenIds = [7, 4], ForcedTokenIds = [1, 3], PrefixCacheMaxBytes = 4096 };
            if (phase == "replay")
            {
                pipeline.Generate(request, reuse);
                Assert.NotNull(reuse.Cache);
            }

            using CancellationTokenSource cancel = new();
            int emitted = 0;
            List<long> reads = [];
            probe.OnProjection = rows =>
            {
                if (phase == "decode" && emitted == 0) return;
                if (phase == "projection" ? rows is 2048 or 3 : rows == 24)
                {
                    reads.Add(rows);
                    cancel.Cancel();
                }
            };
            OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
                pipeline.Generate(request, reuse, _ => emitted++, cancel.Token));
            Assert.Equal(cancel.Token, error.CancellationToken);
            Assert.Equal(phase == "projection" ? 2048L : 24L, Assert.Single(reads));
            Assert.Equal(phase == "decode" ? 1 : 0, emitted);
            Assert.Null(reuse.Cache);
            Assert.Empty(reuse.TokenIds);

            probe.OnProjection = null;
            Assert.Equal(new[] { 1, 3 }, pipeline.Generate(request, reuse).TokenIds);
        }
        finally
        {
            File.Delete(file);
            root.Delete();
        }
    }

    public class ProjectionProbe : DispatchProxy
    {
        internal CpuBackend Cpu { get; set; } = null!;
        internal Action<long>? OnProjection { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            object? result = targetMethod!.Invoke(Cpu, args);
            if (targetMethod.Name == nameof(IBackend.Linear) && args is [Tensor, Tensor, Tensor weight, null])
                OnProjection?.Invoke(weight.Shape[0]);
            return result;
        }
    }

    private static void WriteCheckpoint(string file, bool densePair = false)
    {
        Dictionary<string, Tensor> tensors = [];
        Random random = new(33);
        string prefix = "";
        void Add(string name, params long[] shape)
        {
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            tensors.Add(prefix + name, tensor);
            foreach (ref float x in tensor.AsSpan<float>())
                x = name.Contains("norm.weight", StringComparison.Ordinal) ? 1 : random.NextSingle() * 0.5f - 0.25f;
        }
        void Mlp(string owner, int width)
        {
            Add(owner + "gate_proj.weight", width, 8);
            Add(owner + "up_proj.weight", width, 8);
            Add(owner + "down_proj.weight", 8, width);
        }
        try
        {
            Add("model.word_embeddings.weight", 2051, 8);
            Add("model.norm.weight", 8);
            Add("lm_head.weight", 2051, 8);
            for (int layer = 0; layer < (densePair ? 2 : 3); layer++)
            {
                prefix = $"model.layers.{layer}.";
                Add("input_layernorm.weight", 8);
                Add("post_attention_layernorm.weight", 8);
                if (layer == 0 || densePair) Mlp("mlp.", 16);
                else
                {
                    Add("mlp.gate.weight", 4, 8);
                    Add("mlp.gate.expert_bias", 4);
                    Mlp("mlp.shared_experts.", 4);
                    for (int e = 0; e < 4; e++) Mlp($"mlp.experts.{e}.", 4);
                }
                prefix += "attention.";
                if (layer == 2)
                {
                    Add("q_a_proj.weight", 4, 8);
                    Add("q_a_layernorm.weight", 4);
                    Add("q_b_proj.weight", 12, 4);
                    Add("kv_a_proj_with_mqa.weight", 6, 8);
                    Add("kv_a_layernorm.weight", 4);
                    Add("w_kc", 2, 4, 4);
                    Add("w_vc", 2, 4, 4);
                    Add("g_proj.weight", 2, 8);
                    Add("dense.weight", 8, 8);
                    Add("indexer.wq_b.weight", 8, 4);
                    Add("indexer.wk.weight", 4, 8);
                    Add("indexer.weights_proj.weight", 2, 8);
                    Add("indexer.wk_gate.weight", 4, 8);
                    Add("indexer.wk_gate_ape", 2, 4);
                    Add("indexer.k_norm.weight", 4);
                    Add("indexer.k_norm.bias", 4);
                }
                else
                {
                    Add("A_log", 2);
                    Add("dt_bias", 8);
                    Add("o_norm.weight", 4);
                    foreach (char projection in "qkvfgo") Add($"{projection}_proj.weight", 8, 8);
                    foreach (char conv in "qkv") Add($"{conv}_conv1d.weight", 8, 1, 4);
                    Add("b_proj.weight", 2, 8);
                }
            }
            foreach (string key in new[] { "model.word_embeddings.weight", "lm_head.weight", "model.norm.weight" })
            {
                using Tensor original = tensors[key];
                tensors[key] = original.CastTo(DType.BF16);
            }
            SafeTensorsWriter.Save(file, tensors);
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
    }
}
