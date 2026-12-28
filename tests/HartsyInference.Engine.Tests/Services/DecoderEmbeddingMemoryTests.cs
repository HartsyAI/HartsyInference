using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.Placement;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.Services;

[Collection(GlobalLogSink.Name)]
public sealed class DecoderEmbeddingMemoryTests
{
    private static readonly HostMemoryReading Room = new(1L << 30, 1L << 30, 1L << 30);

    private static ModelSpec Spec(CpuReplacementTests.Fixture file) =>
        new() { Requested = "test", Modality = Modality.Embedding, LocalPath = file.Path };

    [Fact]
    public async Task UnprofiledGpuPreviewNeedsNoHardwareAndDoesNotClaimTheCpuInventory()
    {
        using CpuReplacementTests.Fixture file = new(separateHead: false, allFloat: false, checkpointOnly: true);
        using InferenceEngine engine = new("cuda:61247");
        engine.HostMemoryProbe = () => throw new InvalidOperationException("Unexpected CPU forecast.");
        MemoryFit forecast = await engine.MemoryEstimation.AssessAsync(Spec(file), new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, forecast.Verdict);
        Assert.Null(forecast.Host);
        Assert.Null(forecast.Estimate);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CpuComputeOffRejectsPreviewAndExecutionBeforeAdmission(bool warm)
    {
        using CpuReplacementTests.Fixture file = new(separateHead: false, allFloat: false, checkpointOnly: true);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = Spec(file);
        engine.HostMemoryProbe = () => Room;
        if (warm) await engine.Embeddings.GenerateAsync(spec, new() { Input = ["hi"] });
        engine.HostMemoryProbe = () => throw new InvalidOperationException("Disabled CPU reached admission.");
        MemoryPolicy policy = new() { CpuCompute = "off" };
        ArgumentException preview = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Memory = policy }));
        ArgumentException execution = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Embeddings.GenerateAsync(spec, new() { Input = ["hi"], Memory = policy }));
        Assert.Contains("CPU execution is disabled", preview.Message);
        Assert.Equal(preview.Message, execution.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CpuEmbedsMixedGgufOnColdAndWarmRuns(bool granite)
    {
        using CpuReplacementTests.Fixture file = new(separateHead: false, allFloat: false, granite: granite, checkpointOnly: true);
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => Room;
        ModelSpec spec = Spec(file);
        EmbeddingRequest request = new() { Input = ["hi", "hihi"] };

        EmbeddingResult first = await engine.Embeddings.GenerateAsync(spec, request);
        EmbeddingResult second = await engine.Embeddings.GenerateAsync(spec, request with { Memory = new() { RamReserve = "0" } });
        Assert.Equal(32, first.Dimensions);
        Assert.Equal(2, first.Vectors.Count);
        Assert.True(first.TotalTokens > 0);
        for (int i = 0; i < first.Vectors.Count; i++)
        {
            Assert.Equal(first.Dimensions, first.Vectors[i].Length);
            Assert.All(first.Vectors[i], value => Assert.True(float.IsFinite(value)));
            Assert.Equal(first.Vectors[i], second.Vectors[i]);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public async Task HeaderCountsMatchLiveCpuConversionsAndRelease(bool granite, bool separateHead)
    {
        using CpuReplacementTests.Fixture file = new(separateHead, allFloat: false, granite: granite, checkpointOnly: true);
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => Room;
        ModelSpec spec = Spec(file);
        Task<MemoryFit> Preview() => engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        MemoryFit cold = await Preview();
        Assert.Equal(MemoryFitVerdict.Unknown, cold.Verdict);
        Assert.Contains("tokenized", cold.Reason);
        Assert.Equal(new FileInfo(file.Path).Length, cold.Host!.Estimate.MappedBytes);
        long expected = (257L * 32 * (separateHead ? 2 : 1) + 32 * (32 + 16 + 16 + 32)
            + 32 * (32 + 16 + 16) + 32 * 64 * (granite ? 9 : 5)) * sizeof(float);
        Assert.Equal(expected, cold.Host.Load!.RequiredBytes);
        Assert.Equal(expected, cold.Host.Load.CommitBytes);
        Assert.Equal(expected + new FileInfo(file.Path).Length, cold.Estimate!.PeakResidentBytes);
        (long, long) before = MemoryReservation.PendingHost();
        EmbeddingRequest request = new() { Input = ["hi"] };
        Copies copies = new();
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = copies;
        try
        {
            await engine.Embeddings.GenerateAsync(spec, request);
            Assert.Equal(expected, copies.LiveBytes);
            MemoryPolicy unload = new() { Retention = "unload" };
            MemoryFit warm = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Memory = unload });
            Assert.True(warm.Host!.Load!.Cached);
            Assert.Equal(0, warm.Host.Load.RequiredBytes);
            Assert.Equal(expected, warm.Host.Estimate.OwnedBytes);
            await engine.Embeddings.GenerateAsync(spec, request with { Memory = unload });
            Assert.Equal(0, copies.LiveBytes);
            Assert.False((await Preview()).Host!.Load!.Cached);
            Assert.Equal(before, MemoryReservation.PendingHost());
        }
        finally { Tensor.LifetimeProbe = null; }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task HostShortageMatchesPreviewAndDoesNotPublishAColdDecoder(bool policyLimit)
    {
        using CpuReplacementTests.Fixture file = new(separateHead: false, allFloat: false, checkpointOnly: true);
        MemoryPolicy? policy = policyLimit ? new() { RamLimit = "1KiB" } : null;
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = policy });
        engine.HostMemoryProbe = () => policyLimit ? Room : Room with { AvailableCommitBytes = 1024 };
        ModelSpec spec = Spec(file);
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        (long, long) before = MemoryReservation.PendingHost();
        OutOfHostMemoryException failure = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Embeddings.GenerateAsync(spec, new() { Input = ["hi"] }));
        Assert.Equal(fit.Reason, failure.Message);
        Assert.False((await engine.MemoryEstimation.AssessAsync(spec, new(1, 1))).Host!.Load!.Cached);
        Assert.Equal(before, MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task WarmTokenizedForwardChecksFreshCommitWithoutChargingWeightsAgain()
    {
        using CpuReplacementTests.Fixture file = new(separateHead: false, allFloat: false, checkpointOnly: true);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = Spec(file);
        engine.HostMemoryProbe = () => Room;
        EmbeddingRequest request = new() { Input = ["hi"] };
        (long, long) before = MemoryReservation.PendingHost();
        await engine.Embeddings.GenerateAsync(spec, request);
        engine.HostMemoryProbe = () => Room with { AvailableCommitBytes = 0 };
        OutOfHostMemoryException shortage = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Embeddings.GenerateAsync(spec, request));
        Assert.True(shortage.RequiredBytes > 0);
        engine.HostMemoryProbe = () => Room with { AvailableCommitBytes = shortage.RequiredBytes };
        await engine.Embeddings.GenerateAsync(spec, request);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Embeddings.GenerateAsync(spec, request with { Input = ["hihihihi"] }));
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.Embeddings.GenerateAsync(spec, request with { Memory = new() { RamLimit = "1GiB" } }));
        Assert.Equal(before, MemoryReservation.PendingHost());
    }

    private sealed class Copies : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly List<Tensor> _created = [];
        internal long LiveBytes => _created.Sum(tensor => tensor.OwnedHostBytes);

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread) _created.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor) { }
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) { }
    }
}
