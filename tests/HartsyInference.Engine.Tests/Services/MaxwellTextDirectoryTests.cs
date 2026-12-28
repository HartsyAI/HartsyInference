using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The Maxwell directory is refused by <see cref="HfTextDirectoryLoader.RequireSupported"/> before TextService unloads the model it
/// replaces: a folder without chat_template.jinja, or a config the engine does not run, is named there.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class MaxwellTextDirectoryTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-maxwell-dir-" + Guid.NewGuid().ToString("N"));

    public MaxwellTextDirectoryTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private HfCheckpointInfo Info(bool withTemplate)
    {
        string config = Path.Combine(_root, "config.json");
        File.WriteAllText(config, ReleaseConfig);
        File.WriteAllText(Path.Combine(_root, "tokenizer.json"), "{}");
        if (withTemplate) File.WriteAllText(Path.Combine(_root, "chat_template.jinja"), "{{ messages }}");
        return new HfCheckpointInfo(_root, config, null, null, "maxwell_moe", null);
    }

    /// <summary>The release's config.json fields the parser reads (commit 5dd7c6f of maxwell-model/Maxwell-V1-Flash).</summary>
    private const string ReleaseConfig = """
        {
          "attention_variant": "block_sparse_gqa", "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 6144,
          "max_position_embeddings": 524288, "model_type": "maxwell_moe", "moe_intermediate_size": 512,
          "shared_expert_intermediate_size": 1024, "num_attention_heads": 32, "num_experts": 256, "num_experts_per_tok": 12,
          "num_hidden_layers": 45, "num_key_value_heads": 4, "attention_head_size": 128, "rms_norm_eps": 1e-06,
          "rope_theta": 20000000, "tie_word_embeddings": false, "vocab_size": 200704, "mlp_only_layers": [0, 1, 2],
          "qk_layernorm": true, "enable_hyper_connections": true, "num_residual_streams": 4, "mhc_sinkhorn_iterations": 20,
          "moe_router_enable_expert_bias": true, "router_score_function": "sigmoid", "mtp_num_layers": 1,
          "block_sparse_gqa_indexer_n_heads": 4, "block_sparse_gqa_indexer_head_dim": 128, "block_sparse_gqa_block_size": 128,
          "block_sparse_gqa_topk_blocks": 16, "block_sparse_gqa_total_support_blocks": 32, "block_sparse_gqa_group_reduction": "per_group_max",
          "block_sparse_gqa_prefix_window_size": 1024, "block_sparse_gqa_local_window_size": 1024, "block_sparse_gqa_num_remote_blocks": 16,
          "block_sparse_gqa_layer_freq": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        }
        """;

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task CpuProjectionIsCheckedBeforeReplacementAndRemainsAPartialForecast(bool indexed, bool commit)
    {
        HfCheckpointInfo info = Info(withTemplate: true);
        File.WriteAllText(info.ConfigPath, ReleaseConfig.Replace("200704", "8", StringComparison.Ordinal));
        string file = indexed ? "output.safetensors" : "model.safetensors";
        using Tensor head = new(new TensorShape(8, 2048), DType.BF16);
        SafeTensorsWriter.Save(Path.Combine(_root, file), new Dictionary<string, Tensor> { ["lm_head.weight"] = head });
        if (indexed)
            File.WriteAllText(Path.Combine(_root, HfCheckpointDirectory.IndexFileName),
                """{"weight_map":{"lm_head.weight":"output.safetensors"}}""");

        const long minimum = (2048 + 2 * 8 + 8 * 2048) * sizeof(float);
        long free = minimum - 1;
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(1L << 30, commit ? minimum : free, commit ? free : minimum);
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
        CpuBackend previous = new();
        slot.Backend = previous;
        slot.LoadedPath = "previous-model-directory";
        ModelSpec spec = new() { Requested = _root, Modality = Modality.Text, LocalPath = _root };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
            Device = "cpu", Temperature = 0, MaxTokens = 1,
        };
        MemoryEstimateRequest work = new(1, 1) { Text = request };
        MemoryFit blocked = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
        Assert.Equal(minimum, blocked.Host!.Load!.RequiredBytes);
        Assert.Equal(minimum, blocked.Host.Load.CommitBytes);
        Assert.Equal(8L * 2048 * 2, blocked.Host.Estimate.MappedBytes);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Equal(minimum, error.RequiredBytes);
        Assert.Contains("Maxwell CPU projection", error.Message, StringComparison.Ordinal);
        Assert.Same(previous, slot.Backend);
        Assert.Equal("previous-model-directory", slot.LoadedPath);

        free = minimum;
        Assert.Equal(MemoryFitVerdict.Unknown, (await engine.MemoryEstimation.AssessAsync(spec, work)).Verdict);
        using (MaxwellCpuMemory.Reserve(engine.HostMemoryProbe, 1, "projection", default))
        {
            MemoryFit competing = await engine.MemoryEstimation.AssessAsync(spec, work);
            Assert.True(competing.Host!.Load!.BlockedByReservation);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData("empty", "header")]
    [InlineData("missing", "lm_head.weight")]
    [InlineData("rank", "lm_head.weight")]
    [InlineData("vocab", "lm_head.weight")]
    [InlineData("width", "lm_head.weight")]
    [InlineData("fp8", "lm_head.weight_scale_inv")]
    [InlineData("fp8-shape", "lm_head.weight_scale_inv")]
    [InlineData("fp8-type", "lm_head.weight_scale_inv")]
    [InlineData("string", "mlp_only_layers")]
    [InlineData("null", "mlp_only_layers")]
    [InlineData("fraction", "mlp_only_layers")]
    public async Task InvalidHeaderLeavesTheExistingCpuSlotUntouched(string problem, string field)
    {
        HfCheckpointInfo info = Info(withTemplate: true);
        string path = Path.Combine(info.Root, "model.safetensors");
        if (problem == "empty") File.WriteAllBytes(path, []);
        else
        {
            string config = ReleaseConfig.Replace("200704", "8", StringComparison.Ordinal);
            string? entry = problem switch { "string" => "\"0\"", "null" => "null", "fraction" => "0.25", _ => null };
            if (entry is not null) config = config.Replace("[0, 1, 2]", $"[{entry}, 1, 2]", StringComparison.Ordinal);
            File.WriteAllText(info.ConfigPath, config);
            TensorShape shape = problem == "rank" ? new TensorShape(8 * 2048)
                : new TensorShape(problem == "vocab" ? 7 : 8, problem == "width" ? 2047 : 2048);
            using Tensor head = new(shape, problem.StartsWith("fp8", StringComparison.Ordinal) ? DType.F8E4M3 : DType.BF16);
            string key = problem == "missing" ? "model.embed_tokens.weight" : "lm_head.weight";
            Dictionary<string, Tensor> tensors = new() { [key] = head };
            using Tensor scale = new(new TensorShape(1, problem == "fp8-shape" ? 15 : 16),
                problem == "fp8-type" ? DType.U8 : DType.F32);
            if (problem is "fp8-shape" or "fp8-type") tensors["lm_head.weight_scale_inv"] = scale;
            SafeTensorsWriter.Save(path, tensors);
        }
        using InferenceEngine engine = new("cpu");
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
        CpuBackend previous = new();
        slot.Backend = previous;
        slot.LoadedPath = "previous-model-directory";
        ModelSpec spec = new() { Requested = _root, Modality = Modality.Text, LocalPath = _root };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
            Device = "cpu", Temperature = 0, MaxTokens = 1,
        };

        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request });
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("header", preview.Reason, StringComparison.OrdinalIgnoreCase);
        HartsyInferenceException error = await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Contains(field, error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Same(previous, slot.Backend);
        Assert.Equal("previous-model-directory", slot.LoadedPath);
    }

    [Fact]
    public void ScaledHeadCountsTheGridAndTheWholeDecode()
    {
        HfCheckpointInfo info = Info(withTemplate: true);
        File.WriteAllText(info.ConfigPath, ReleaseConfig.Replace("200704", "8", StringComparison.Ordinal));
        using Tensor head = new(new TensorShape(8, 2048), DType.F8E4M3);
        using Tensor scale = new(new TensorShape(1, 16), DType.F32);
        SafeTensorsWriter.Save(Path.Combine(_root, "model.safetensors"),
            new Dictionary<string, Tensor> { ["lm_head.weight"] = head, ["lm_head.weight_scale_inv"] = scale });
        MaxwellCpuMemory profile = MaxwellCpuMemory.Read(info);
        Assert.Equal(8 * 2048 + 16 * sizeof(float), profile.MappedHeadBytes);
        Assert.Equal((2048 + 2 * 8 + 8 * 2048) * sizeof(float), profile.ProjectionBytes);
    }

    [Fact]
    public void Directory_WithoutChatTemplate_IsRefusedBeforeAnyLoad()
    {
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => HfTextDirectoryLoader.RequireSupported(Info(withTemplate: false)));

        Assert.Contains("chat_template.jinja", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Directory_WithConfigAndTemplate_PassesTheCheck()
    {
        HfTextDirectoryLoader.RequireSupported(Info(withTemplate: true));
    }

    [Theory]
    [InlineData("vulkan:0")]
    [InlineData("vulkan")]
    public void NonCudaGpu_IsRefusedForMaxwell(string device)
    {
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => TextService.RequireMaxwellPlacement(device));

        Assert.Contains("CUDA", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("cuda:0")]
    [InlineData("cpu")]
    public void CudaAndCpu_PassTheMaxwellPlacementCheck(string device)
    {
        TextService.RequireMaxwellPlacement(device);
    }

    /// <summary>A refused non-CUDA Maxwell request leaves the model its slot holds in place: the refusal is raised before the slot unloads.
    /// The slot's backend is a sentinel that must come back unchanged, with the path of the model it was loaded from.</summary>
    [Fact]
    public async Task RefusedNonCudaMaxwell_LeavesTheLoadedModelInPlace()
    {
        HfCheckpointInfo info = Info(withTemplate: true);
        // An empty safetensors header ("{}", eight length bytes first): the placement planner maps the weights before the load is refused.
        File.WriteAllBytes(Path.Combine(info.Root, "model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}']);
        using InferenceEngine engine = new("cpu");
        TextService text = (TextService)engine.Text;
        TextDeviceSlot slot = text.EnsureSlot("vulkan:0");
        CpuBackend previous = new();
        slot.Backend = previous;
        slot.LoadedPath = "previous-model-directory";

        ModelSpec spec = new() { Requested = info.Root, Modality = Modality.Text, LocalPath = info.Root };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
            Device = "vulkan:0",
            Temperature = 0,
            MaxTokens = 1,
        };
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request }));
        NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Equal(preview.Message, error.Message);

        Assert.Contains("CUDA", error.Message, StringComparison.Ordinal);
        Assert.Same(previous, slot.Backend);
        Assert.Equal("previous-model-directory", slot.LoadedPath);
    }
}
