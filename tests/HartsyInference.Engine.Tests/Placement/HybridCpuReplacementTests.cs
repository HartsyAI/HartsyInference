using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Real CPU loads of small mixed-attention GGUFs. Keep references past the switch to verify
/// that the loader explicitly disposed the storage, without depending on garbage collection.</summary>
public sealed class HybridCpuReplacementTests
{
    private static readonly MemoryPolicy Policy = new() { Retention = "keep", RamReserve = "0", RamLimit = "64MiB" };

    private static IDisposable Settings() => KnobProfile.Create("hybrid-cpu-switch")
        .With(EngineKnobs.ContinuousBatching, false).With(EngineKnobs.TextContextTokens, 0)
        .With(EngineKnobs.AllowDownloads, false).Push();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OnlyTheFullAttentionLayerMaterializesHostKv(bool moe)
    {
        using IDisposable settings = Settings();
        using Fixture fixture = new(moe, untile: false);
        using CpuBackend cpu = new();
        using GgufLoader header = new();
        header.Load(fixture.Path);
        HybridMemoryProfile profile = HybridMemoryProfile.Read(header, cpu.Capabilities, 32, null, null);
        Assert.Equal(2 * 2 * 8 * sizeof(float), profile.HostKvPerToken);
        using Qwen35Model model = Qwen35Model.Load(fixture.Path, 32, dequantizeToF32: true);
        Assert.Equal(0, TextService.OwnedKvHostBytes(model.ContextCache));
        Assert.Equal(0, model.RecurrentMirrors().Sum(static tensor => tensor.OwnedHostBytes));
        model.ForwardLastLogits(cpu, [1, 2]);
        Assert.True(profile.Recurrent > 0);
        Assert.Equal(profile.Recurrent, model.RecurrentMirrors().Sum(static tensor => tensor.OwnedHostBytes));
        Assert.Equal(32 * profile.HostKvPerToken, TextService.OwnedKvHostBytes(model.ContextCache));
        Assert.Equal(0, model.ContextCache.KeyPrefix(0).OwnedHostBytes);
        Assert.Equal(0, model.ContextCache.ValuePrefix(0).OwnedHostBytes);
    }

    [Fact]
    public void EagerOnlyBackendDoesNotUploadTheGraphEmbeddingTable()
    {
        using IDisposable settings = KnobProfile.Create("hybrid-embedding").With(EngineKnobs.SsmGraph, true).Push();
        using Fixture fixture = new(moe: false, untile: false);
        using GgufLoader header = new();
        header.Load(fixture.Path);
        Core.Backends.BackendCapabilities vk = new() { Name = "Vulkan (test)", SupportsQuantized = true, SupportsF16 = true };
        HybridMemoryProfile eager = HybridMemoryProfile.Read(header, vk, 32, null, null, graphDecodeSupported: false);
        HybridMemoryProfile graph = HybridMemoryProfile.Read(header, vk, 32, null, null, graphDecodeSupported: true);
        Assert.Equal(eager.Execution, graph.Execution);
        Assert.Equal(257 * 32 * sizeof(float), graph.DeviceWeights - eager.DeviceWeights);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task ReplacementCreditsOnlyOwnedWeightsAndDisposesThemOnSwitch(bool moe, bool untile)
    {
        using IDisposable settings = Settings();
        using Fixture first = new(moe, untile);
        using Fixture next = new(false, false);
        using InferenceEngine engine = new("cpu");
        DeploymentStatus initial = await engine.Text.DeployAsync(first.Request);
        Assert.True(initial.State == DeploymentState.Ready, initial.Problem);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Qwen35Model trunk = Assert.IsType<Qwen35Model>(slot.SsmModel!.Model);
        Assert.Equal(moe, trunk.HasUntiedHead);
        if (moe) Assert.NotEmpty(trunk.EnumerateExpertWeights());
        else Assert.Empty(trunk.EnumerateExpertWeights());
        Tensor head = trunk.HeadTable;
        Tensor[] expanded;
        await slot.Lock.WaitAsync();
        try
        {
            // The original expert stacks and fused matrices need not appear in EnumerateWeights.
            expanded = [.. trunk.OwnedGgufWeights];
        }
        finally
        {
            slot.Lock.Release();
        }
        Assert.NotEmpty(expanded);
        Assert.Contains(trunk.EnumerateWeights(), t => !t.OwnsMemory);
        MemoryEstimateRequest Preview(MemoryPolicy memory) => new(1, 1)
        {
            Text = new TextRequest { Messages = [], Memory = memory },
        };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(next.Request.Model, Preview(Policy));
        Assert.Equal(first.Expected, fit.Placement!.ReplaceableHostBytes);
        Assert.Equal(0, fit.Placement.ReplaceableDeviceBytes);
        Assert.True(fit.Placement.Feasible, fit.Placement.Reason);

        MemoryPolicy limit = Policy with { RamLimit = "1" };
        MemoryFit denied = await engine.MemoryEstimation.AssessAsync(next.Request.Model, Preview(limit));
        Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
        DeploymentStatus blocked = await engine.Text.DeployAsync(next.Request with { Memory = limit });
        Assert.Equal(DeploymentState.Failed, blocked.State);
        Assert.Same(trunk, slot.SsmModel!.Model);
        Read(head);

        DeploymentStatus replacement = await engine.Text.DeployAsync(next.Request);
        Assert.True(replacement.State == DeploymentState.Ready, replacement.Problem);
        Assert.Throws<ObjectDisposedException>(() => Read(head));
        foreach (Tensor tensor in expanded) Assert.Throws<ObjectDisposedException>(() => Read(tensor));
        LoadedModelPlacement loaded = Assert.Single(engine.Text.LoadedPlacements);
        Assert.Equal(next.Path, loaded.ModelPath);
        Assert.Equal(0, loaded.Placement.ReplaceableHostBytes);
        Assert.Equal(fit.Placement.HostRequiredBytes, loaded.Placement.HostRequiredBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RankTwoExpertRoutersAreWidenedOnceAndOwnedByTheTrunk(bool packed)
    {
        using Fixture fixture = new(moe: true, untile: false, mixedRouters: true);
        using GgufLoader header = new();
        header.Load(fixture.Path);
        BackendCapabilities backend = new() { Name = "fixture", SupportsQuantized = packed };
        HybridMemoryProfile routers = HybridMemoryProfile.Measure(
            header.Descriptors.Values.Where(d => d.Name.Contains(".ffn_gate_inp", StringComparison.Ordinal)),
            backend, false, 0, 0, 0, 32);
        // Two layers, each with a [2, 32] router and a [1, 32] shared-expert gate.
        const long bytes = 2 * (2 + 1) * 32 * sizeof(float);
        Assert.Equal(bytes, routers.Execution);
        Assert.Equal(bytes, routers.DeviceWeights);

        Tensor[] owned;
        using (Qwen35Model trunk = Qwen35Model.Load(fixture.Path, 32, dequantizeToF32: !packed))
        {
            owned = [.. trunk.OwnedGgufWeights.Where(t => t.OwnsMemory &&
                (t.Shape == new TensorShape(2, 32) || t.Shape == new TensorShape(1, 32)))];
            Assert.Equal(4, owned.Length);
            Assert.All(owned, t =>
            {
                Assert.Equal(DType.F32, t.DType);
                Assert.Equal(0f, Read(t));
            });
            Assert.Equal(routers.Execution, owned.Sum(t => t.ElementCount * sizeof(float)));
            Assert.NotEmpty(trunk.EnumerateExpertWeights());
            Assert.All(trunk.EnumerateExpertWeights(), t => Assert.Equal(packed ? DType.Q8_0 : DType.F32, t.DType));
        }
        foreach (Tensor tensor in owned) Assert.Throws<ObjectDisposedException>(() => Read(tensor));
    }

    [Fact]
    public async Task RequiresIdleExclusiveProfileButIndependentVisionDoesNotHideTheTrunk()
    {
        using IDisposable settings = Settings();
        using Fixture fixture = new(false, false);
        using InferenceEngine engine = new("cpu");
        DeploymentStatus initial = await engine.Text.DeployAsync(fixture.Request);
        Assert.True(initial.State == DeploymentState.Ready, initial.Problem);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        long Credit() => TextService.ReplaceableCpuWeights(slot, "other.gguf");
        Assert.Equal(0, Credit());
        await slot.Lock.WaitAsync();
        try
        {
            TextPlacement plan = slot.PlannedPlacement!;
            Assert.True(plan.Feasible);
            Assert.Equal(TextPlacementMode.Cpu, plan.Mode);
            Assert.NotNull(plan.Hybrid);
            Assert.Equal("cpu", Assert.Single(plan.Devices));
            Assert.Equal(0, TextService.ReplaceableCpuWeights(slot, fixture.Path));
            Assert.Equal(fixture.Expected, Credit());
            slot.EnterLease();
            try { Assert.Equal(0, Credit()); }
            finally { slot.ExitLease(); }
            slot.PlannedPlacement = plan with { Hybrid = null };
            Assert.Equal(0, Credit());
            slot.PlannedPlacement = plan with { Feasible = false };
            Assert.Equal(0, Credit());
            slot.PlannedPlacement = plan with { Devices = ["cpu", "cuda:0"] };
            Assert.Equal(0, Credit());
            slot.PlannedPlacement = plan;
            slot.ExtraStageBackends = [];
            Assert.Equal(0, Credit());
            slot.ExtraStageBackends = null;
            SsmGenerationPipeline pipeline = slot.SsmPipeline!;
            slot.SsmPipeline = null;
            Assert.Equal(0, Credit());
            slot.SsmPipeline = pipeline;

            // A text-only request can still load the sidecar eagerly alongside the decoder.
            slot.VisionPath = "mmproj-F16.gguf";
            slot.SpliceVision = new Tower();
            Assert.Equal(fixture.Expected, Credit());
            TextService.ReleaseCpuWeights(slot);
            Read(Assert.IsType<Qwen35Model>(slot.SsmModel!.Model).HeadTable);
        }
        finally
        {
            slot.Lock.Release();
        }
    }

    private static float Read(Tensor tensor) => tensor.AsReadOnlySpan<float>()[0];

    private sealed class Tower : IVlmImageEncoder
    {
        public int TokensPerImage => 1;
        public int ImageSize => 1;
        public float[] ImageMean => [0, 0, 0];
        public float[] ImageStd => [1, 1, 1];
        public string Family => "qwen3vl";
        public Tensor Encode(IBackend backend, Tensor pixelValues) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private sealed class Fixture : IDisposable
    {
        public string Path { get; } = System.IO.Path.Combine(Directory.CreateTempSubdirectory("hartsy-hybrid-").FullName, "model.gguf");
        public DeploymentRequest Request => new()
        {
            DeploymentId = Path, Model = new ModelSpec { Requested = Path, LocalPath = Path, Modality = Modality.Text },
            Device = "cpu", Memory = Policy,
        };
        public long Expected { get; }

        public Fixture(bool moe, bool untile, bool mixedRouters = false)
        {
            try
            {
                string arch = moe ? "qwen35moe" : "qwen35";
                int heads = untile ? 4 : 2, inner = heads * 16, conv = 64 + inner;
                using GgufWriter writer = new(Path);
                writer.SetMetadata("general.architecture", arch);
                void Set(string key, int value) => writer.SetMetadata($"{arch}.{key}", (uint)value);
                Set("embedding_length", 32);
                Set("block_count", 2);
                Set("feed_forward_length", 32);
                Set("attention.head_count", 4);
                Set("attention.head_count_kv", 2);
                Set("attention.key_length", 8);
                Set("rope.dimension_count", 8);
                Set("full_attention_interval", 2);
                Set("ssm.conv_kernel", 4);
                Set("ssm.state_size", 16);
                Set("ssm.group_count", 2);
                Set("ssm.time_step_rank", heads);
                Set("ssm.inner_size", inner);
                if (moe)
                {
                    Set("expert_count", 2);
                    Set("expert_used_count", 1);
                    Set("expert_feed_forward_length", 32);
                    if (mixedRouters) Set("expert_shared_feed_forward_length", 32);
                }
                string[] tokens = new string[257];
                for (int i = 0; i < 256; i++) tokens[i] = ByteLevelCodec.EncodeBytes([(byte)i]);
                tokens[256] = "hi";
                writer.SetMetadata("tokenizer.ggml.model", "gpt2");
                writer.SetMetadata("tokenizer.ggml.tokens", tokens);
                writer.SetMetadata("tokenizer.ggml.merges", new[] { "h i" });

                long elements = 0;
                void Add(string key, DType type, params long[] shape)
                {
                    TensorShape dims = new(shape);
                    writer.AddTensor(key, dims, type, () => new Tensor(dims, type));
                    // CPU widens every Q8 projection and host-consumed half tensor.
                    if (type != DType.F32) elements += dims.ElementCount;
                }
                Add("token_embd.weight", DType.Q8_0, 257, 32);
                if (moe) Add("output.weight", DType.Q8_0, 257, 32);
                Add("output_norm.weight", DType.F32, 32);
                for (int i = 0; i < 2; i++)
                {
                    string p = $"blk.{i}.";
                    Add(p + "attn_norm.weight", DType.F32, 32);
                    Add(p + "post_attention_norm.weight", DType.F32, 32);
                    if (moe)
                    {
                        if (mixedRouters)
                        {
                            Add(p + "ffn_gate_inp.weight", i == 0 ? DType.F16 : DType.Q8_0, 2, 32);
                            Add(p + "ffn_gate_inp_shexp.weight", i == 0 ? DType.BF16 : DType.Q8_0, 1, 32);
                            foreach (string projection in new[] { "gate", "up", "down" })
                                Add(p + $"ffn_{projection}_shexp.weight", DType.F32, 32, 32);
                        }
                        else Add(p + "ffn_gate_inp.weight", DType.F32, 2, 32);
                        Add(p + "ffn_gate_exps.weight", DType.Q8_0, 2, 32, 32);
                        Add(p + "ffn_up_exps.weight", DType.Q8_0, 2, 32, 32);
                        Add(p + "ffn_down_exps.weight", DType.Q8_0, 2, 32, 32);
                    }
                    else
                    {
                        Add(p + "ffn_gate.weight", DType.Q8_0, 32, 32);
                        Add(p + "ffn_up.weight", DType.Q8_0, 32, 32);
                        Add(p + "ffn_down.weight", DType.Q8_0, 32, 32);
                    }
                }
                Add("blk.0.attn_qkv_gate.weight", DType.Q8_0, conv + inner, 32);
                Add("blk.0.ssm_beta_alpha.weight", DType.Q8_0, 2 * heads, 32);
                Add("blk.0.ssm_a", DType.F16, heads);
                Add("blk.0.ssm_dt.bias", DType.F32, heads);
                Add("blk.0.ssm_norm.weight", DType.F32, 16);
                Add("blk.0.ssm_conv1d.weight", DType.F16, conv, 4);
                Add("blk.0.ssm_out.weight", DType.Q8_0, 32, inner);
                Add("blk.1.attn_q.weight", DType.Q8_0, 64, 32);
                Add("blk.1.attn_k.weight", DType.Q8_0, 16, 32);
                Add("blk.1.attn_v.weight", DType.Q8_0, 16, 32);
                Add("blk.1.attn_output.weight", DType.Q8_0, 32, 32);
                Add("blk.1.attn_q_norm.weight", DType.F32, 8);
                Add("blk.1.attn_k_norm.weight", DType.F32, 8);
                writer.Flush();
                // Untiling retains the two fused sources and allocates their four reordered pieces.
                // The reordered time-step vector replaces a mapping. The other replacements dispose
                // their original private buffers, even though those tensors remain on the disposal list.
                if (untile) elements += (conv + inner + 2 * heads) * 32 + heads;
                Expected = elements * sizeof(float);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            File.Delete(Path);
            Directory.Delete(System.IO.Path.GetDirectoryName(Path)!);
        }
    }
}
