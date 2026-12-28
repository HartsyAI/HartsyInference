using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.GlmLoop;

/// <summary>A deterministic, four-layer GLM loop model against an independent PyTorch F32 reference.</summary>
public sealed class GlmLoopTextDecoderTests
{
    private const string Config = """
        {
          "model_type": "glm_loop", "eos_token_id": [10],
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
        TinyWeights weights = new();
        using GlmLoopTextDecoder model = new(new CpuBackend(), config, weights, 4);
        Assert.Equal(4, weights.FoldedSources.Count);
        foreach (Tensor source in weights.FoldedSources)
            Assert.Throws<ObjectDisposedException>(() => { _ = source.AsReadOnlySpan<float>().Length; });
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NarrowRouterIsReleasedWhenItsOwnedF32CopyIsCreated(bool bf16)
    {
        using JsonDocument json = JsonDocument.Parse(Config);
        TinyWeights weights = new() { RouterType = bf16 ? DType.BF16 : DType.F16 };
        using GlmLoopTextDecoder model = new(new CpuBackend(), new GlmLoopTextConfig(json.RootElement), weights, 4);
        Assert.Equal(3, weights.Routers.Count);
        foreach (Tensor router in weights.Routers)
            Assert.Throws<ObjectDisposedException>(() => { _ = router.AsReadOnlySpan<ushort>().Length; });
        using Tensor logits = model.Forward([2]);
        Assert.Equal(new TensorShape(1, 11), logits.Shape);
        Assert.All(logits.AsReadOnlySpan<float>().ToArray(), x => Assert.True(float.IsFinite(x)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WindowedNarrowHeadMatchesWholeProjectionIncludingTheTail(bool bf16)
    {
        using CpuBackend cpu = new();
        TinyWeights weights = new();
        using Tensor head = weights.Read("lm_head.weight");
        using Tensor narrow = head.CastTo(bf16 ? DType.BF16 : DType.F16);
        using Tensor input = weights.Read("model.language_model.layers.0.mlp.gate_proj.weight");
        using Tensor expected = new(new TensorShape(8, 11), DType.F32);
        using Tensor actual = new(expected.Shape, DType.F32);
        cpu.Linear(expected, input, narrow, bias: null);
        ProjectionOps.ProjectHostHead(cpu, actual, input, narrow, windowRows: 4);
        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void CancellingDuringExpertLoadReleasesThePartialLayerAndItsPredecessors()
    {
        using JsonDocument json = JsonDocument.Parse(Config);
        GlmLoopTextConfig config = new(json.RootElement);
        using CpuBackend cpu = new();
        using CancellationTokenSource cancel = new();
        List<Tensor> opened = [];
        TinyWeights weights = new()
        {
            OnRead = (name, tensor) =>
            {
                opened.Add(tensor);
                if (name.EndsWith(".experts.0.gate_proj.weight", StringComparison.Ordinal)) cancel.Cancel();
            },
        };
        OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
        {
            using GlmLoopTextDecoder decoder = new(cpu, config, weights, 4, cancel.Token);
        });
        Assert.Equal(cancel.Token, error.CancellationToken);
        Assert.DoesNotContain("model.language_model.layers.1.mlp.experts.1.gate_proj.weight", weights.Names);
        foreach (Tensor tensor in opened)
            Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>().Length; });
        using GlmLoopTextDecoder retry = new(cpu, config, new TinyWeights(), 4);
        using Tensor logits = retry.Forward([2]);
        Check(logits, 0, 1);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CancellationBetweenHeadTilesStopsBeforeTheNextReadAndReleasesScratch(bool bf16)
    {
        using CpuBackend cpu = new();
        using CancellationTokenSource cancel = new();
        IBackend backend = DispatchProxy.Create<IBackend, HeadProbe>();
        HeadProbe probe = (HeadProbe)backend;
        probe.Cancel = cancel;
        TinyWeights weights = new();
        using Tensor head = weights.Read("lm_head.weight");
        using Tensor narrow = head.CastTo(bf16 ? DType.BF16 : DType.F16);
        using Tensor input = weights.Read("model.language_model.layers.0.mlp.gate_proj.weight");
        using Tensor result = new(new TensorShape(8, 11), DType.F32);
        OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
            ProjectionOps.ProjectHostHead(backend, result, input, narrow, 4, cancel.Token));
        Assert.Equal(cancel.Token, error.CancellationToken);
        Assert.Equal(1, probe.Reads);
        Assert.Throws<ObjectDisposedException>(() => { _ = probe.Result.AsReadOnlySpan<float>().Length; });
        Assert.Throws<ObjectDisposedException>(() => { _ = probe.Slice.AsReadOnlySpan<ushort>().Length; });
        ProjectionOps.ProjectHostHead(cpu, result, input, narrow, 4, CancellationToken.None);
        Assert.All(result.AsReadOnlySpan<float>().ToArray(), value => Assert.True(float.IsFinite(value)));
    }

    [Fact]
    public void PublicCpuDecoderMapsTheLocalReleaseLayoutAndReleasesTheFile()
    {
        WithLocalRelease((path, cpu) =>
        {
            using GlmLoopTextDecoder mapped = GlmLoopTextDecoder.Open(path, 4);
            using Tensor logits = mapped.Forward([2, 1, 9, 5]);
            Check(logits, 0, 4);
            CheckGeneration(path, cpu);
        });
    }

    [Fact]
    public void CancelAfterEmissionRetainsOnlyCommittedPromptAndAllowsRetry()
    {
        WithLocalRelease((path, cpu) =>
        {
            (ILlmTokenizer tokenizer, IChatTemplate template) = GlmLoopTextModel.ReadPromptAssets(path);
            using GlmLoopTextModel model = GlmLoopTextModel.Load(cpu, path, 64, tokenizer, template, CancellationToken.None);
            Assert.Same(tokenizer, model.Tokenizer);
            Assert.Same(template, model.Template);
            Assert.Equal(4L * 2 * (2 + 4) * 4 * sizeof(float), model.FoldedBytes);
            using RetainedSequence reuse = new();
            using CancellationTokenSource cancel = new();
            TextGenerationPipeline pipeline = new(model, tokenizer, template);
            GenerationRequest request = new() { RawTokenIds = [2, 1, 9, 5], ForcedTokenIds = [1, 3], PrefixCacheMaxBytes = 4096 };
            List<int> emitted = [];
            OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
                pipeline.Generate(request, reuse, id => { emitted.Add(id); cancel.Cancel(); }, cancel.Token));
            Assert.Equal(cancel.Token, error.CancellationToken);
            Assert.Equal(1, Assert.Single(emitted));
            Assert.Equal(new[] { 2, 1, 9, 5 }, reuse.TokenIds);
            Assert.Equal(4, reuse.Cache!.Length);

            GenerationResult retry = pipeline.Generate(request, reuse);
            Assert.Equal(3, retry.ReusedPromptTokens);
            Assert.Equal(new[] { 1, 3 }, retry.TokenIds);
        });
    }

    private static void WithLocalRelease(Action<string, CpuBackend> run)
    {
        using JsonDocument json = JsonDocument.Parse(Config);
        TinyWeights source = new();
        using CpuBackend cpu = new();
        using (GlmLoopTextDecoder seed = new(cpu, new GlmLoopTextConfig(json.RootElement), source, 4))
            Assert.Equal(0, seed.Length);
        string path = Directory.CreateTempSubdirectory("glm-loop-").FullName;
        Dictionary<string, Tensor> weights = source.Names.ToDictionary(key => key, source.Read, StringComparer.Ordinal);
        try
        {
            File.WriteAllText(Path.Combine(path, "config.json"), Config);
            SafeTensorsWriter.Save(Path.Combine(path, "model.safetensors"), weights);
            WritePromptAssets(path);
            run(path, cpu);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
            Directory.Delete(path, recursive: true);
        }
    }

    private static void WritePromptAssets(string path)
    {
        File.WriteAllText(Path.Combine(path, "tokenizer.json"), """
            {
              "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
              "decoder": {"type":"ByteLevel"},
              "added_tokens": [{"content":"<end>","id":10,"special":true}],
              "model":{"type":"BPE","vocab":{"0":0,"1":1,"2":2,"3":3,"4":4,"5":5,"6":6,"7":7,"8":8,"9":9},"merges":["8 8"]}
            }
            """);
        File.WriteAllText(Path.Combine(path, "tokenizer_config.json"), """{"eos_token":"<end>"}""");
        File.WriteAllText(Path.Combine(path, "chat_template.jinja"), "{{ messages[0].content }}");
    }

    private static void CheckGeneration(string path, CpuBackend cpu)
    {
        using GlmLoopTextModel model = GlmLoopTextModel.Load(cpu, path, 64);
        StreamedDecodeChecks.CheckUnretainedAndRetainedGeneration(model);
        int[] ids = model.Template.Encode(model.Tokenizer, [new("user", "2195")], addGenerationPrompt: true);
        Assert.Equal(new[] { 2, 1, 9, 5 }, ids);
        TextGenerationPipeline pipeline = new(model, model.Tokenizer, model.Template);
        GenerationResult generated = pipeline.Generate(new GenerationRequest
        {
            Prompt = "2195",
            MaxTokens = 1,
            Sampling = SamplingOptions.GreedyPreset,
        });
        Assert.Equal("1", generated.Text);
        Assert.Equal(4, generated.PromptTokens);
        using ISequenceState state = model.CreateSequenceState(new SequenceStateOptions(4));
        using ISequenceState other = model.CreateSequenceState(new SequenceStateOptions(64));
        using Tensor hidden = model.Prefill(new PrefillChunk(ids, 0), state);
        using Tensor result = model.ProjectLogits(hidden, 4);
        using Tensor flat = result.IntoShape(new TensorShape(4, 11));
        Check(flat, 0, 4);

        // Crossing the internal prefill boundary does not disturb a second sequence's rollback and next token.
        int[] repeated = Enumerable.Repeat(ids, 9).SelectMany(static row => row).ToArray();
        using Tensor last = model.Prefill(new PrefillChunk(repeated, 0, LastRowOnly: true), other);
        Assert.Equal(repeated.Length, other.Length);
        state.Truncate(3);
        using Tensor next = model.DecodeBatch([5], [state]);
        using Tensor final = model.ProjectLogits(next, 1);
        using Tensor row = final.IntoShape(new TensorShape(1, 11));
        Check(row, 3, 1);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MappedMxfp8UsesOneScalePer32InputsPerRow(bool useRawBytes)
    {
        string path = Directory.CreateTempSubdirectory("glm-loop-mx-").FullName;
        const string projection = "model.language_model.layers.1.mlp.experts.0.up_proj.weight";
        const string folded = "model.language_model.layers.0.self_attn.kv_b_proj.weight";
        using Tensor values = new(new TensorShape(2, 64), DType.F8E4M3);
        using Tensor scales = new(new TensorShape(2, 2), useRawBytes ? DType.U8 : DType.F8E8M0);
        values.AsSpan<byte>().Fill(0x38); // E4M3 one
        ReadOnlySpan<byte> grid = [127, 128, 126, 129];
        grid.CopyTo(scales.AsSpan<byte>());
        try
        {
            SafeTensorsWriter.Save(Path.Combine(path, "model.safetensors"), new Dictionary<string, Tensor>
            {
                [projection] = values, [projection + "_scale_inv"] = scales, [folded] = values, [folded + "_scale_inv"] = scales,
            });
            using GlmLoopCheckpoint source = new(path);
            using Tensor weight = source.Read(projection);
            Assert.Equal(DType.F8E4M3, weight.DType);
            Assert.Null(weight.QuantInfo!.Fp8BlockScaleInv);
            using Tensor input = new(new TensorShape(1, 64), DType.F32);
            using Tensor result = new(new TensorShape(1, 2), DType.F32);
            using CpuBackend cpu = new();
            input.AsSpan<float>().Fill(1);
            cpu.Linear(result, input, weight, null);
            Assert.Equal([96f, 144f], result.AsReadOnlySpan<float>().ToArray());
            using Tensor dense = source.Read(folded);
            Assert.Equal(DType.F32, dense.DType);
            cpu.Linear(result, input, dense, null);
            Assert.Equal([96f, 144f], result.AsReadOnlySpan<float>().ToArray());
        }
        finally
        {
            Directory.Delete(path, recursive: true);
        }
    }

    [Fact]
    public void RoutedAndSharedMxfp8DownProjectionsMatchTheSameWeightsInF32()
    {
        // Widen only the expert intermediates to one 32-value scale group. Keep the first eight gate/up
        // rows and zero the added rows so both model variants evaluate exactly the same SwiGLU.
        string config = Config.Replace("\"moe_intermediate_size\": 8", "\"moe_intermediate_size\": 32", StringComparison.Ordinal);
        using JsonDocument seedConfig = JsonDocument.Parse(Config);
        TinyWeights source = new();
        using CpuBackend cpu = new();
        using (GlmLoopTextDecoder seed = new(cpu, new GlmLoopTextConfig(seedConfig.RootElement), source, 4))
            Assert.Equal(0, seed.Length);
        string path = Directory.CreateTempSubdirectory("glm-loop-routed-").FullName;
        Dictionary<string, Tensor> plain = new(StringComparer.Ordinal);
        Dictionary<string, Tensor> packed = new(StringComparer.Ordinal);
        try
        {
            foreach (string name in source.Names)
            {
                if (!name.Contains(".experts.", StringComparison.Ordinal) && !name.Contains(".shared_experts.", StringComparison.Ordinal))
                {
                    plain[name] = packed[name] = source.Read(name);
                    continue;
                }
                if (!name.EndsWith(".down_proj.weight", StringComparison.Ordinal))
                {
                    Tensor wide = new(new TensorShape(32, 8), DType.F32);
                    plain[name] = packed[name] = wide;
                    wide.AsSpan<float>().Clear();
                    using Tensor original = source.Read(name);
                    original.AsReadOnlySpan<float>().CopyTo(wide.AsSpan<float>());
                    continue;
                }
                Tensor dense = plain[name] = new Tensor(new TensorShape(8, 32), DType.F32);
                Tensor codes = packed[name] = new Tensor(dense.Shape, DType.F8E4M3);
                Tensor scales = packed[name + "_scale_inv"] = new Tensor(new TensorShape(8, 1), DType.F8E8M0);
                for (int r = 0; r < 8; r++)
                {
                    bool positive = r % 2 == 0;
                    scales.AsSpan<byte>()[r] = (byte)(123 + r % 3);
                    codes.AsSpan<byte>().Slice(r * 32, 32).Fill(positive ? (byte)0x38 : (byte)0xb8);
                    dense.AsSpan<float>().Slice(r * 32, 32).Fill(MathF.ScaleB(positive ? 1 : -1, r % 3 - 4));
                }
            }

            File.WriteAllText(Path.Combine(path, "config.json"), config);
            float[] Run(Dictionary<string, Tensor> weights)
            {
                SafeTensorsWriter.Save(Path.Combine(path, "model.safetensors"), weights);
                using GlmLoopTextDecoder model = GlmLoopTextDecoder.Open(path, 4);
                using Tensor logits = model.Forward([2, 1, 9, 5]);
                return logits.AsReadOnlySpan<float>().ToArray();
            }
            float[] expected = Run(plain), actual = Run(packed);
            Assert.Equal(expected, actual);
            Assert.All(actual, score => Assert.True(float.IsFinite(score)));
        }
        finally
        {
            foreach (Tensor tensor in plain.Values.Concat(packed.Values).Distinct()) tensor.Dispose();
            Directory.Delete(path, recursive: true);
        }
    }

    public class HeadProbe : DispatchProxy
    {
        internal CancellationTokenSource Cancel { get; set; } = null!;
        internal Tensor Slice { get; private set; } = null!;
        internal Tensor Result { get; private set; } = null!;
        internal int Reads { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device") return DeviceKind.Cpu;
            if (targetMethod?.Name != nameof(IBackend.Linear) || args is not [Tensor result, Tensor, Tensor weight, null])
                throw new InvalidOperationException($"Unexpected call {targetMethod?.Name}.");
            Reads++;
            Slice = weight;
            Result = result;
            Cancel.Cancel();
            return null;
        }
    }

    private sealed class TinyWeights : IModelWeightSource
    {
        public Action<string, Tensor>? OnRead { get; init; }
        public DType RouterType { get; init; } = DType.F32;
        public List<Tensor> Routers { get; } = [];
        public List<Tensor> FoldedSources { get; } = [];

        private readonly HashSet<string> _names = [];
        public IEnumerable<string> Names => _names;

        public Tensor Read(string name)
        {
            if (name.Contains(".indexer.", StringComparison.Ordinal)
                && !name.Contains(".layers.0.", StringComparison.Ordinal) && !name.Contains(".layers.1.", StringComparison.Ordinal))
                throw new KeyNotFoundException(name);
            _names.Add(name);
            Tensor tensor = new(Shape(name), DType.F32);
            OnRead?.Invoke(name, tensor);
            if (name.EndsWith(".kv_b_proj.weight", StringComparison.Ordinal)) FoldedSources.Add(tensor);
            int seed = 0;
            foreach (char c in name) seed = (seed * 31 + c) % 65521;
            float shift = name.EndsWith("norm.weight", StringComparison.Ordinal) ? 1f : 0f;
            Span<float> data = tensor.AsSpan<float>();
            for (int i = 0; i < data.Length; i++)
            {
                seed = (seed * 25173 + 13849) % 65536;
                data[i] = (seed - 32768) / 131072f + shift;
            }
            if (name.EndsWith(".mlp.gate.weight", StringComparison.Ordinal) && RouterType != DType.F32)
            {
                using (tensor)
                {
                    Tensor narrow = tensor.CastTo(RouterType);
                    Routers.Add(narrow);
                    return narrow;
                }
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
