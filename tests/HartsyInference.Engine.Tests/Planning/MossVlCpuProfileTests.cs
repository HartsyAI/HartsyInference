using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.LLM.Models.MossVl;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(HostMemoryCountersCollection.Name)]
public sealed class MossVlCpuProfileTests : IDisposable
{
    private const long Widened = (2 * 64 * 32 + 32 * (32 + 16 + 16 + 32) + 3 * 64 * 32) * sizeof(float);
    private const long Fused = (32 * (32 + 16 + 16) + 2 * 64 * 32) * sizeof(float);
    private const long Floor = Widened + Fused;
    private const string Config = """
        {
          "model_type": "moss_vl", "image_token_id": 0, "video_token_id": 1, "vision_start_token_id": 2, "vision_end_token_id": 3,
          "text_config": { "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "intermediate_size": 64, "vocab_size": 64, "cross_attention_layers": [], "rope_scaling": { "mrope_section": [2,1,1] } },
          "vision_config": { "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "patch_size": 2,
            "spatial_merge_size": 2, "num_position_embeddings": 4, "out_hidden_size": 32, "deepstack_visual_indexes": [] }
        }
        """;
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("hartsy-moss-profile-");
    private readonly ModelSpec _spec;
    private static readonly TextRequest Input = new()
    {
        Device = "cpu", Messages = [new TextMessage { Role = TextRole.User, Content = "hello" }], MaxTokens = 1,
    };

    public MossVlCpuProfileTests()
    {
        string path = Path.Combine(_root.FullName, "model.gguf");
        _spec = new ModelSpec { Requested = path, Modality = Modality.Text, LocalPath = path };
        File.WriteAllText(Path.Combine(_root.FullName, "config.json"), Config);
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", "moss_vl");
        // The sibling config overrides these dimensions and selects just block zero.
        writer.SetMetadata("moss_vl.block_count", 2u);
        writer.SetMetadata("moss_vl.cross_layer_indexes", new int[] { 0 });
        void Add(string key, DType type, params long[] shape)
        {
            TensorShape dims = new(shape);
            writer.AddTensor(key, dims, type, () => new Tensor(dims, type));
        }
        Add("token_embd.weight", DType.Q8_0, 64, 32);
        Add("output.weight", DType.Q8_0, 64, 32);
        Add("output_norm.weight", DType.F32, 32);
        Add("mm.separator.weight", DType.F32, 32);
        Add("blk.0.attn_norm.weight", DType.F32, 32);
        Add("blk.0.ffn_norm.weight", DType.F32, 32);
        Add("blk.0.attn_q_norm.weight", DType.F32, 8);
        Add("blk.0.attn_k_norm.weight", DType.F32, 8);
        Add("blk.0.attn_q.weight", DType.Q8_0, 32, 32);
        Add("blk.0.attn_k.weight", DType.Q4_0, 16, 32);
        Add("blk.0.attn_v.weight", DType.Q8_0, 16, 32);
        Add("blk.0.attn_output.weight", DType.Q8_0, 32, 32);
        Add("blk.0.ffn_gate.weight", DType.Q4_0, 64, 32);
        Add("blk.0.ffn_up.weight", DType.Q8_0, 64, 32);
        Add("blk.0.ffn_down.weight", DType.Q4_0, 32, 64);
        Add("blk.1.cross_attn_q.weight", DType.Q8_0, 32, 32);
        Add("v.pos_emb.weight", DType.Q8_0, 32, 32);
        writer.Flush();
    }

    public void Dispose() => _root.Delete(recursive: true);

    [Fact]
    public void MandatoryCopiesMatchPreparedDecoderAndSkipVision()
    {
        MossVlCpuProfile profile = Assert.IsType<MossVlCpuProfile>(MossVlCpuProfile.Read(_spec.LocalPath!));
        Assert.Equal(Widened, profile.Widened);
        Assert.Equal(Fused, profile.Fused);
        using JsonDocument json = JsonDocument.Parse(Config);
        using IBackend cpu = new CpuBackend();
        using MossVlTextDecoder decoder = MossVlTextDecoder.OpenGguf(_spec.LocalPath!, MossVlConfig.FromJson(json.RootElement),
            new MossVlLoadOptions { Backend = cpu });
        // The separate output head leaves the embedding out of the preload enumeration.
        Tensor[] matrices = decoder.Model.EnumerateWeights().Append(decoder.Model.EmbeddingTable!)
            .Where(t => t.Shape.Rank == 2).ToArray();
        Assert.All(matrices, t => Assert.Equal(DType.F32, t.DType));
        Assert.Equal(profile.Estimate.FirmBytes, matrices.Sum(t => t.ElementCount * sizeof(float)));
        File.Delete(Path.Combine(_root.FullName, "config.json"));
        MossVlCpuProfile header = Assert.IsType<MossVlCpuProfile>(MossVlCpuProfile.Read(_spec.LocalPath!));
        Assert.Equal(Widened + 32 * 32 * sizeof(float), header.Widened);
        Assert.Equal(0, header.Fused);
    }

    [Theory]
    [InlineData("host")]
    [InlineData("commit")]
    [InlineData("limit")]
    public async Task ForecastAndLoadRejectBeforeBackendAndEviction(string shortage)
    {
        using InferenceEngine engine = new("cpu", new EngineOptions
        {
            Memory = shortage == "limit" ? new() { RamLimit = "1" } : null,
        });
        engine.HostMemoryProbe = () => new(4 * Floor, shortage == "host" ? Floor - 1 : 2 * Floor,
            shortage == "commit" ? Floor - 1 : 2 * Floor);
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(_spec, new(1, 1) { Text = Input });
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(Floor, fit.Host!.Estimate.FirmBytes);
        Assert.Contains("MOSS-VL CPU decoder copies alone", fit.Reason);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(
            () => engine.Text.GenerateAsync(_spec, Input));
        Assert.Equal(Floor, refusal.RequiredBytes);
        Assert.Equal(fit.Reason, refusal.Message);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.Null(slot.Backend);
        slot.LoadedPath = "previous.gguf";
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Text.GenerateAsync(_spec, Input));
        Assert.Equal("previous.gguf", slot.LoadedPath);
        slot.LoadedPath = null;
    }

    [Fact]
    public async Task GenerousCapCannotCertifyUnmeasuredVisionAndGeneration()
    {
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new(4 * Floor, 2 * Floor, 2 * Floor);
        TextRequest capped = Input with { Memory = new() { RamLimit = "1GiB" } };
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(_spec, new(1, 1) { Text = capped });
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("vision tower", preview.Reason);
        Assert.False(preview.Host!.Estimate.Declared);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(_spec, capped));
        Assert.Null(((TextService)engine.Text).SlotFor("cpu")?.Backend);
    }

    [Fact]
    public async Task PressureAfterEvictionRechecksAndReleasesBothReservations()
    {
        using InferenceEngine engine = new("cpu");
        int reads = 0;
        engine.HostMemoryProbe = () => new(4 * Floor, ++reads == 1 ? Floor : Floor - 1, Floor);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Text.GenerateAsync(_spec, Input));
        Assert.Equal(2, reads);
        Assert.Equal(Floor, MemoryReservation.Available("host", Floor));
        Assert.Equal(Floor, MemoryReservation.Available("commit", Floor));
    }

    [Fact]
    public async Task NewlyMeasurableCommitStopsTheLoadBeforeBackendCreation()
    {
        using InferenceEngine engine = new("cpu");
        int reads = 0;
        engine.HostMemoryProbe = () => new(4 * Floor, 2 * Floor, ++reads == 1 ? null : 0);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(
            () => engine.Text.GenerateAsync(_spec, Input));
        Assert.Equal(2, reads);
        Assert.Contains("commit", error.Message);
        Assert.Equal(Floor, error.RequiredBytes);
        Assert.Null(((TextService)engine.Text).SlotFor("cpu")!.Backend);
        Assert.Equal(Floor, MemoryReservation.Available("host", Floor));
        Assert.Equal(Floor, MemoryReservation.Available("commit", Floor));
    }

    [Fact]
    public async Task PendingLoadReducesAvailableRoomAndWarmPreviewDoesNotChargeTheDecoderAgain()
    {
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new(4 * Floor, Floor, Floor);
        using MemoryReservation held = MemoryReservation.AcquireHost(engine.HostMemoryProbe(), 1, default);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(_spec, new(1, 1) { Text = Input });
        Assert.Equal(MemoryFitVerdict.Infeasible, preview.Verdict);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(
            () => engine.Text.GenerateAsync(_spec, Input));
        Assert.True(refusal.BlockedByReservation);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        slot.LoadedPath = _spec.LocalPath;
        try
        {
            MemoryFit warm = await engine.MemoryEstimation.AssessAsync(_spec, new(1, 1) { Text = Input });
            Assert.Equal(MemoryFitVerdict.Unknown, warm.Verdict);
            Assert.Null(warm.Host);
        }
        finally
        {
            slot.LoadedPath = null;
        }
    }

    [Fact]
    public void ProjectionCacheHasNoStandaloneDecoderFloor()
    {
        string path = Path.Combine(_root.FullName, "cache.gguf");
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "moss_vl");
            writer.Flush();
        }
        Assert.Null(MossVlCpuProfile.Read(path));
        Assert.Throws<NotSupportedException>(() => MossVlCpuProfile.Reserve(path, new(Floor, Floor, Floor),
            new MemoryPolicy { RamLimit = "1GiB" }, default));
    }
}
