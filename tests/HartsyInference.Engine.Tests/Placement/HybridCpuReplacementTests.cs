using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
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

    private static GgufTensorDescriptor Matrix(string name, DType type, int input, int output) => new()
    {
        Name = name, Shape = new TensorShape(input, output), DType = type, GgufTypeId = 0, RelativeOffset = 0,
    };

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void CpuLogitsWidenOnlyTheActualHead(bool separate, bool halfHead)
    {
        const int hidden = 32, vocab = 257;
        using CpuBackend cpu = new();
        List<GgufTensorDescriptor> tensors = [Matrix("token_embd.weight", DType.F16, hidden, vocab)];
        if (separate) tensors.Add(Matrix("output.weight", halfHead ? DType.F16 : DType.F32, hidden, vocab));
        HybridMemoryProfile profile = HybridMemoryProfile.Measure(tensors, cpu.Capabilities, false, 0, 0, 0, 32);
        // LinearTransB releases the widened head before ProjectLast copies the native logits.
        int temporary = halfHead ? hidden * vocab : vocab;
        Assert.Equal((hidden + vocab + temporary) * sizeof(float), profile.CpuLogitsScratch);
        Assert.Equal(0, profile.CpuProjectionScratch);
        Assert.Equal(0, profile.Execution);
    }

    [Fact]
    public void RejectsMissingEmbeddingsAndMismatchedHeadsBeforeRetiringTheLiveModel()
    {
        using CpuBackend cpu = new();
        GgufTensorDescriptor output = Matrix("output.weight", DType.F32, 32, 256);
        Assert.Throws<InvalidDataException>(() => HybridMemoryProfile.Measure([output], cpu.Capabilities, false, 0, 0, 0, 32));
        Assert.Throws<InvalidDataException>(() => HybridMemoryProfile.Measure(
            [output, Matrix("token_embd.weight", DType.F32, 32, 257)], cpu.Capabilities, false, 0, 0, 0, 32));
    }

    [Fact]
    public void CpuTrunkWidensOneHalfProjectionAtATimeAndSkipsTheDraft()
    {
        using CpuBackend cpu = new();
        GgufTensorDescriptor[] tensors =
        [
            Matrix("token_embd.weight", DType.F32, 32, 257),
            Matrix("blk.0.ffn_gate.weight", DType.F16, 32, 64),
            Matrix("blk.0.ffn_down.weight", DType.F16, 64, 32),
            Matrix("blk.1.ffn_up.weight", DType.F16, 32, 128),
        ];
        HybridMemoryProfile profile = HybridMemoryProfile.Measure(tensors, cpu.Capabilities, false, 0, 0, 0, 32, trunkLayers: 1);
        Assert.Equal(32 * 64 * sizeof(float), profile.CpuProjectionScratch);
        Assert.Equal((32 + 2 * 257) * sizeof(float), profile.CpuLogitsScratch);
        Assert.Equal(0, profile.Execution);
    }

    [Fact]
    public void WarmCpuDecodeChargesTheHeadAgainAfterCacheGrowth()
    {
        HybridMemoryProfile profile = new(0, 0, 1024 * 8, 0, 0, 0, 8, 8, 0, 0)
        {
            CpuProjectionScratch = 1024, CpuLogitsScratch = 128 * 1024,
        };
        TextPlacement loaded = new(TextPlacementMode.Cpu, true, ["cpu"], 0, 0, 0, "loaded")
        {
            Hybrid = profile, HybridPrefillBytesPerToken = 1024, ContextTokens = 1024,
        };
        TextPlacement Check(long room) => TextService.ForecastHybridRun(loaded, Policy, 1, 1024, 1024, 4096,
            1024, false, true, false, room, room, null);

        long extra = profile.CpuLogitsScratch + 1024 * profile.HostKvPerToken;
        TextPlacement fit = Check(extra);
        Assert.True(fit.Feasible, fit.Reason);
        HybridMemoryProfile cold = profile with { Growth = (1024, 3072), Execution = 2048 * 8 };
        Assert.Equal((2048 * 8L + profile.CpuLogitsScratch, "decode"), cold.CpuPeak(2048, 1024, 1));
        Assert.Equal("KV growth", (cold with { CpuLogitsScratch = 0 }).CpuPeak(2048, 1024, 1).Phase);
        Assert.Equal("decode", fit.HostPeakPhase);
        Assert.Equal(extra, fit.HostRequiredBytes);
        Assert.False(Check(extra - 1).Feasible);
        Assert.Equal(129 * 1024, profile.CpuWorkspace(1024, 128));
    }

    [Theory]
    [InlineData(2, false)]
    [InlineData(4, true)]
    public void SenseNovaSharesPhysicalWeightsButEachVisitOwnsItsState(int streams, bool slotMask)
    {
        const int context = 32;
        using IDisposable settings = Settings();
        using Fixture fixture = new(moe: false, untile: true, loopStreams: streams,
            slotMask: slotMask ? [true, false, true, true, false, true, false] : null);
        using CpuBackend cpu = new();
        using GgufLoader header = new();
        header.Load(fixture.Path);
        HybridMemoryProfile profile = HybridMemoryProfile.Read(header, cpu.Capabilities, context, null, null);
        long scan = (392 + 2 * 32 + streams * 32 + 2 * streams + streams * streams) * sizeof(float);
        Assert.Equal(scan, profile.CpuPrefillRow(0));
        // [linear, attention, linear] twice. The fallback interval applies to physical layers.
        Assert.Equal(4 * (4 * 16 * 16 + 3 * 128) * sizeof(float), profile.Recurrent);
        Assert.Equal(2 * 2 * 2 * 8 * sizeof(float), profile.HostKvPerToken);
        Tensor[] owned;
        using (Qwen35Model model = Qwen35Model.Load(fixture.Path, context, dequantizeToF32: true))
        {
            Assert.Equal(new[] { 0, 1, 2, 0, 1, 2 }, model.LoopPlan!.Plan);
            // The private list tracks conversions, and enumeration also includes the native mHC
            // routers and constants. Ignore borrowed views and tensors released during conversion.
            owned = [.. model.OwnedGgufWeights.Concat(model.EnumerateWeights())
                .Distinct<Tensor>(ReferenceEqualityComparer.Instance).Where(t => t.OwnedHostBytes > 0)];
            long retained = profile.Execution - (2 * profile.Recurrent + context * profile.HostKvPerToken);
            Assert.Equal(fixture.Expected, retained);
            Assert.Equal(retained, owned.Sum(t => t.OwnedHostBytes));
            Assert.Equal(0, TextService.OwnedKvHostBytes(model.ContextCache));
            Assert.Empty(model.RecurrentMirrors());
            float[] logits = model.ForwardLastLogits(cpu, [1, 2]);
            Assert.Equal(257, logits.Length);
            Assert.All(logits, value => Assert.True(float.IsFinite(value)));
            Tensor[] mirrors = [.. model.RecurrentMirrors()];
            Assert.Equal(profile.Recurrent, mirrors.Sum(t => t.OwnedHostBytes));
            Assert.Equal(context * profile.HostKvPerToken, TextService.OwnedKvHostBytes(model.ContextCache));
            Assert.NotSame(model.ContextCache.KeyPrefix(1), model.ContextCache.KeyPrefix(4));
            model.ResetState();
            Assert.Equal(0, model.CurrentPosition);
            Assert.Equal(logits, model.ForwardLastLogits(cpu, [1, 2]));
            Assert.Equal(mirrors, model.RecurrentMirrors());
            Assert.Equal(retained, owned.Sum(t => t.OwnedHostBytes));
        }
        Assert.All(owned, t => Assert.Equal(0, t.OwnedHostBytes));
    }

    [Fact]
    public async Task SenseNovaCpuPreviewMatchesLoadAndRejectsATinyCapBeforeLoading()
    {
        using IDisposable settings = Settings();
        using Fixture fixture = new(moe: false, untile: true, loopStreams: 2);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = fixture.Request.Model;
        TextRequest work = new() { Messages = [], RawTokenIds = [65, 66], MaxTokens = 1, Temperature = 0, Memory = Policy };
        Task<MemoryFit> Preview(TextRequest request) => engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request });

        MemoryPolicy limit = Policy with { RamLimit = "1" };
        Assert.Equal(MemoryFitVerdict.Infeasible, (await Preview(work with { Memory = limit })).Verdict);
        DeploymentStatus denied = await engine.Text.DeployAsync(fixture.Request with { Memory = limit });
        Assert.Equal(DeploymentState.Failed, denied.State);
        Assert.Empty(engine.Text.LoadedPlacements);

        MemoryFit cold = await Preview(work);
        Assert.Equal(MemoryFitVerdict.Resident, cold.Verdict);
        TextResult result = await engine.Text.GenerateAsync(spec, work);
        TextPlacement loaded = Assert.Single(engine.Text.LoadedPlacements).Placement;
        Assert.Equal(TextPlacementMode.Cpu, loaded.Mode);
        Assert.NotNull(loaded.Hybrid);
        Assert.Equal(cold.Placement!.HostRequiredBytes, loaded.HostRequiredBytes);
        Assert.Equal(cold.Placement.PromptTokens, result.PromptTokens);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Qwen35Model trunk = Assert.IsType<Qwen35Model>(slot.SsmModel!.Model);
        Assert.Equal("F32", cold.Placement.KvCacheType);
        Assert.Equal(cold.Placement.KvCacheType, loaded.KvCacheType);
        Assert.Equal(trunk.KvStorageDType.ToString(), loaded.CurrentKvCacheType);
        Assert.Equal(trunk.ContextCapacity, loaded.CurrentKvCapacityTokens);
        int position = trunk.CurrentPosition;
        Assert.InRange(position, 2, 3);
        MemoryFit warm = await Preview(work);
        Assert.Equal(MemoryFitVerdict.Resident, warm.Verdict);
        Assert.True(warm.Placement!.HostRequiredBytes < loaded.HostRequiredBytes);
        Assert.Equal(loaded.CurrentKvCacheType, warm.Placement.KvCacheType);
        await engine.Text.GenerateAsync(spec, work);
        Assert.Same(trunk, slot.SsmModel!.Model);
        Assert.Equal(position, trunk.CurrentPosition);
    }

    [Theory]
    [InlineData(3, 2, false)]
    [InlineData(2, int.MaxValue, false)]
    [InlineData(2, 2, true)]
    public void SenseNovaRejectsInvalidLoopMetadataDuringHeaderPlanning(int streams, int count, bool conflictingMask)
    {
        // Slot four must repeat the attention kind of slot one.
        using Fixture fixture = new(moe: false, untile: true, loopStreams: streams, loopCount: count,
            slotMask: conflictingMask ? [true, false, true, true, true, true, false] : null);
        using CpuBackend cpu = new();
        using GgufLoader header = new();
        header.Load(fixture.Path);
        Assert.Throws<InvalidDataException>(() => HybridMemoryProfile.Read(header, cpu.Capabilities, 32, null, null));
    }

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
    public void EagerQ8GatherReadsIdenticalRowsWithoutAFullHostCopy()
    {
        using Fixture fixture = new(moe: false, untile: false, nonzeroEmbedding: true);
        using GgufLoader header = new();
        header.Load(fixture.Path);
        BackendCapabilities cuda = new() { Name = "cuda", SupportsQuantized = true };
        HybridMemoryProfile profile = HybridMemoryProfile.Read(header, cuda, 32, null, null);
        Assert.Equal(257 * 32 * sizeof(float), profile.PackedGatherBytes);
        using Qwen35Model expanded = Qwen35Model.Load(fixture.Path, 32);
        using Qwen35Model packed = Qwen35Model.Load(fixture.Path, 32, false, null, packedGather: true);
        long Owned(Qwen35Model model) => model.OwnedGgufWeights.Sum(t => t.OwnedHostBytes);
        Assert.Equal(profile.PackedGatherBytes, Owned(expanded) - Owned(packed));
        int[] ids = [0, 256, 42, 0];
        using Tensor expected = new(new TensorShape(1, ids.Length, 32), DType.F32);
        using Tensor actual = new(expected.Shape, DType.F32);
        expanded.EmbedLookup(expected, ids);
        packed.EmbedLookup(actual, ids);
        Assert.Equal(1f, expected.AsSpan<float>()[0]);
        Assert.Equal(expected.AsSpan<float>().ToArray(), actual.AsSpan<float>().ToArray());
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
    public async Task RejectedColdKeepDoesNotPreventIdleReclamation()
    {
        using IDisposable settings = Settings();
        using Fixture fixture = new(moe: false, untile: true, loopStreams: 2);
        using InferenceEngine engine = new("cpu");
        TextRequest work = new()
        {
            Messages = [], RawTokenIds = [65, 66], ForcedTokenIds = [67], MaxTokens = 1, Memory = Policy,
        };
        HartsyInferenceException error = await Assert.ThrowsAsync<HartsyInferenceException>(
            () => engine.Text.GenerateAsync(fixture.Request.Model, work));
        Assert.Contains("Teacher forcing", error.Message);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.NotNull(slot.SsmModel);
        Assert.NotNull(slot.PlannedPlacement?.Hybrid);
        Assert.False(slot.KeepUntilUnload);

        engine.HostMemoryProbe = () => new(4096, 0, null);
        Assert.Equal(1, engine.Text.ReleaseIdleModels(1024));
        Assert.Null(slot.SsmModel);
        Assert.Null(slot.Backend);
    }

    [Fact]
    public async Task IdleReclamationRespectsWarmKeepUntilExplicitUnloadAndProtectsNamedDeployments()
    {
        using IDisposable settings = Settings();
        using Fixture fixture = new(moe: false, untile: true, loopStreams: 2);
        using InferenceEngine engine = new("cpu");
        MemoryPolicy automatic = Policy with { Retention = null };
        TextRequest work = new()
        {
            Messages = [], RawTokenIds = [65, 66], MaxTokens = 1, Temperature = 0, Memory = automatic, AlwaysFreeMemory = false,
        };
        await engine.Text.GenerateAsync(fixture.Request.Model, work);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.False(slot.KeepUntilUnload);
        Assert.NotNull(slot.SsmModel);
        await engine.Text.GenerateAsync(fixture.Request.Model, work with { Memory = Policy });
        Assert.True(slot.KeepUntilUnload);
        Assert.Equal(0, engine.Text.ReleaseIdleModels(long.MaxValue));
        Assert.True(engine.Text.Unload("cpu"));
        Assert.False(slot.KeepUntilUnload);

        await engine.Text.GenerateAsync(fixture.Request.Model, work);
        Assert.Equal(1, engine.Text.ReleaseIdleModels(long.MaxValue));
        Assert.Null(slot.SsmModel);
        Assert.Null(slot.Backend);

        DeploymentStatus deployed = await engine.Text.DeployAsync(fixture.Request with { Memory = automatic });
        Assert.True(deployed.State == DeploymentState.Ready, deployed.Problem);
        Assert.False(slot.KeepUntilUnload);
        Assert.Equal(0, engine.Text.ReleaseIdleModels(long.MaxValue));
        Assert.NotNull(slot.SsmModel);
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

        public Fixture(bool moe, bool untile, bool mixedRouters = false, int? loopStreams = null, bool[]? slotMask = null, int loopCount = 2,
            bool nonzeroEmbedding = false)
        {
            try
            {
                string arch = loopStreams.HasValue ? Qwen35Model.SenseNovaLoopArchitecture : moe ? "qwen35moe" : "qwen35";
                int heads = untile ? 4 : 2, inner = heads * 16, conv = 64 + inner;
                using GgufWriter writer = new(Path);
                writer.SetMetadata("general.architecture", arch);
                void Set(string key, int value) => writer.SetMetadata($"{arch}.{key}", (uint)value);
                Set("embedding_length", 32);
                Set("block_count", loopStreams.HasValue ? 7 : 2);
                Set("feed_forward_length", 32);
                Set("attention.head_count", 4);
                Set("attention.head_count_kv", 2);
                Set("attention.key_length", 8);
                Set("rope.dimension_count", 8);
                // An explicit slot mask must override the interval, including for later visits.
                Set("full_attention_interval", slotMask is not null ? 1 : 2);
                Set("ssm.conv_kernel", 4);
                Set("ssm.state_size", 16);
                Set("ssm.group_count", 2);
                Set("ssm.time_step_rank", heads);
                Set("ssm.inner_size", inner);
                if (loopStreams is int streams)
                {
                    Set("nextn_predict_layers", 1);
                    Set("loop.start", 0);
                    Set("loop.end", 3);
                    Set("loop.count", loopCount);
                    Set("mhc.start", 0);
                    Set("mhc.end", 3);
                    Set("mhc.streams", streams);
                    Set("mhc.iterations", 20);
                    if (slotMask is not null) writer.SetMetadata($"{arch}.attention.recurrent_layers", slotMask);
                }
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
                    writer.AddTensor(key, dims, type, () =>
                    {
                        Tensor tensor = new(dims, type);
                        if (nonzeroEmbedding && key == "token_embd.weight")
                        {
                            Span<byte> bytes = tensor.AsSpan<byte>();
                            for (int i = 0; i < bytes.Length; i += 34)
                            {
                                BitConverter.TryWriteBytes(bytes[i..], (Half)1);
                                bytes.Slice(i + 2, 32).Fill((byte)(1 + i / 34 % 100));
                            }
                        }
                        return tensor;
                    });
                    // CPU widens every Q8 projection and host-consumed half tensor.
                    if (type != DType.F32) elements += dims.ElementCount;
                }
                Add("token_embd.weight", DType.Q8_0, 257, 32);
                if (moe) Add("output.weight", DType.Q8_0, 257, 32);
                Add("output_norm.weight", DType.F32, 32);
                for (int i = 0; i < (loopStreams.HasValue ? 3 : 2); i++)
                {
                    string p = $"blk.{i}.";
                    Add(p + "attn_norm.weight", DType.F32, 32);
                    Add(p + "post_attention_norm.weight", DType.F32, 32);
                    if (loopStreams is int hc)
                    {
                        int mix = hc * (hc + 2);
                        foreach (string router in new[] { "hc_attn_fn", "hc_ffn_fn" })
                        {
                            Add(p + router + ".weight", DType.F32, mix, hc * 32);
                            Add(p + router + ".bias", DType.F32, mix);
                        }
                    }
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
                void Linear(string p)
                {
                    Add(p + "attn_qkv_gate.weight", DType.Q8_0, conv + inner, 32);
                    Add(p + "ssm_beta_alpha.weight", DType.Q8_0, 2 * heads, 32);
                    Add(p + "ssm_a", DType.F16, heads);
                    Add(p + "ssm_dt.bias", DType.F32, heads);
                    Add(p + "ssm_norm.weight", DType.F32, 16);
                    Add(p + "ssm_conv1d.weight", DType.F16, conv, 4);
                    Add(p + "ssm_out.weight", DType.Q8_0, 32, inner);
                }
                Linear("blk.0.");
                if (loopStreams.HasValue)
                {
                    Linear("blk.2.");
                    Add("blk.6.nextn.eh_proj.weight", DType.Q8_0, 32, 64);
                }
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
                if (untile) elements += (loopStreams.HasValue ? 2 : 1) * ((conv + inner + 2 * heads) * 32 + heads);
                if (loopStreams is int n)
                {
                    elements -= 32 * 64; // MTP source released after expansion.
                    int flat = n * 32, mix = n * (n + 2);
                    elements += 3 * 2 * mix * (flat + 1) + flat + 3 + n; // physical routers and constants
                }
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
