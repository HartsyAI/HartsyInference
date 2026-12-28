using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.MemoryAdmission;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Exercise standalone DINOv2 admission with a complete header and a backend that cannot run inference.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class Dinov2ServiceTests : IDisposable
{
    private const string LastBias = "encoder.layer.11.mlp.fc2.bias";
    private static readonly VisionRequest Image = new()
    {
        Mode = VisionMode.Embed, Image = new ImageData { Width = 2, Height = 1, Rgb = [1, 2, 3, 4, 5, 6] },
    };

    private readonly string _path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.safetensors");

    [Theory]
    [InlineData("dinov2", false)]
    [InlineData("clip", true)]
    [InlineData("", false)]
    public async Task CpuRamLimitRefusesTheSameEmbeddingBeforeAnyWeightLoad(string selector, bool serverLimit)
    {
        long mapped = WriteSmall();
        MemoryPolicy limit = new() { RamLimit = "1MiB" };
        using InferenceEngine engine = HeaderOnlyEngine(serverLimit ? limit : null);
        ModelSpec spec = ModelResolver.Resolve(selector, _path, Modality.Vision);
        MemoryPolicy request = new() { RamLimit = serverLimit ? "1GiB" : limit.RamLimit, Retention = "unload" };
        MemoryEstimateRequest work = new(2, 1) { Memory = request };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Contains("DINOv2", fit.Reason);
        Assert.Contains("RAM limit", fit.Reason);
        Assert.Equal(mapped, fit.Host!.Estimate.MappedBytes);
        Assert.Equal("dinov2-small", fit.Estimate!.FamilyId);
        Assert.True(fit.Estimate.PeakResidentBytes > mapped);
        MemoryEstimate resized = await engine.MemoryEstimation.EstimateAsync(spec, work with { Width = 1040, Height = 520 });
        Assert.Equal(fit.Estimate.PeakResidentBytes, resized.PeakResidentBytes);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Vision.RunAsync(spec, Image with { Memory = request }));
        Assert.Equal(fit.Reason, error.Message);
        Assert.Equal(fit.Estimate.PeakResidentBytes, error.RequiredBytes);
        Assert.Equal(1L << 20, error.AvailableBytes);
        Assert.False(error.BlockedByReservation);
        Assert.Equal(error.RequiredBytes - (1L << 20), fit.Host.ImageEmbedding!.Shortfall!.DeficitBytes);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        using FileStream released = File.Open(_path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [Theory]
    [InlineData("host", "physical RAM")]
    [InlineData("commit", "commit")]
    public async Task ReservationShortfallIsTemporaryOnlyWhenEveryOtherConstraintFits(string pool, string resource)
    {
        WriteSmall();
        using InferenceEngine engine = HeaderOnlyEngine();
        ModelSpec spec = ModelResolver.Resolve("dinov2", _path, Modality.Vision);
        MemoryEstimateRequest request = new(2, 1);
        MemoryFit initial = await engine.MemoryEstimation.AssessAsync(spec, request);
        Assert.Equal(MemoryFitVerdict.Resident, initial.Verdict);
        using (MemoryReservation lease = MemoryReservation.Acquire([new MemoryClaim(pool, 8L << 30, long.MaxValue)]))
        {
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, request);
            HostMemoryShortfall shortfall = Assert.IsType<HostMemoryShortfall>(fit.Host!.ImageEmbedding!.Shortfall);
            Assert.Equal(resource, shortfall.Resource);
            Assert.True(shortfall.BlockedByReservation);
            OutOfHostMemoryException denied = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Vision.RunAsync(spec, Image));
            Assert.True(denied.BlockedByReservation);
            Assert.Equal(0, denied.AvailableBytes);
            Assert.Equal(denied.RequiredBytes, shortfall.DeficitBytes);
            Assert.Equal(fit.Reason, denied.Message);
            MemoryFit limited = await engine.MemoryEstimation.AssessAsync(spec, request with { Memory = new() { RamLimit = "1MiB" } });
            Assert.False(limited.Host!.ImageEmbedding!.Shortfall!.BlockedByReservation);
        }
        Assert.Equal(MemoryFitVerdict.Resident, (await engine.MemoryEstimation.AssessAsync(spec, request)).Verdict);
    }

    [Fact]
    public async Task ImpossibleBatchIsRejectedBeforeGpuInitializationOrFileAccess()
    {
        using InferenceEngine engine = new("cuda:61484");
        ModelSpec spec = new() { Requested = "dinov2", Modality = Modality.Vision, LocalPath = "missing.safetensors" };
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1, Batch: 2)));
        await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(VisionRequestValidator.MaxSide + 1, 1)));
    }

    [Fact]
    public async Task PreviewValidatesTheSourceImageEvenThoughTheEncoderUsesAFixedGrid()
    {
        WriteSmall();
        using InferenceEngine engine = HeaderOnlyEngine();
        ModelSpec spec = ModelResolver.Resolve("dinov2", _path, Modality.Vision);
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(2, 1, Batch: 2)));
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(2, 1, Frames: 2)));
        await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(VisionRequestValidator.MaxSide + 1, 1)));
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    [Fact]
    public async Task MalformedLateProjectionFailsBothChecksWithoutPublishingTheMapping()
    {
        WriteSmall(malformed: true);
        using InferenceEngine engine = HeaderOnlyEngine();
        ModelSpec spec = ModelResolver.Resolve(_path, null, Modality.Vision);
        InvalidDataException preview = await Assert.ThrowsAsync<InvalidDataException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(2, 1)));
        InvalidDataException run = await Assert.ThrowsAsync<InvalidDataException>(() => engine.Vision.RunAsync(spec, Image));
        Assert.Contains(LastBias, preview.Message);
        Assert.Equal(preview.Message, run.Message);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        using FileStream released = File.Open(_path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task CpuForwardRecheckSeesOnlyTheMappingsStillBorrowedByTheEncoder(bool bf16, bool mixed)
    {
        WriteSmall(half: bf16 ? DType.BF16 : DType.F16, borrowedBias: mixed);
        using InferenceEngine engine = HeaderOnlyEngine();
        ModelSpec spec = ModelResolver.Resolve("dinov2", _path, Modality.Vision);
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(2, 1));
        ImageEmbeddingBudget budget = Assert.IsType<ImageEmbeddingBudget>(fit.Host!.ImageEmbedding);
        Assert.True(budget.WeightCopyBytes > 0);
        long mapped = MmapHandle.LiveMappedBytes, native = NativeBuffer.LiveBytes;
        long fileBytes = new FileInfo(_path).Length;
        using CancellationTokenSource stop = new();
        List<(long Mapping, long Owned)> readings = [];
        engine.HostMemoryProbe = () =>
        {
            readings.Add((MmapHandle.LiveMappedBytes - mapped, NativeBuffer.LiveBytes - native));
            if (readings.Count == 3) stop.Cancel();
            return new HostMemoryReading(16L << 30, 8L << 30, 8L << 30);
        };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Vision.RunAsync(spec, Image, stop.Token));
        Assert.Equal(3, readings.Count);
        Assert.Equal((fileBytes, 0L), readings[1]);
        Assert.Equal((mixed ? fileBytes : 0L, budget.WeightCopyBytes), readings[2]);
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    [Theory]
    [InlineData(2)] // before conversion
    [InlineData(3)] // before forward
    public async Task CancellationDuringCpuRecheckReleasesTheColdEntryBeforeEncoding(int cancelAt)
    {
        WriteSmall();
        using InferenceEngine engine = HeaderOnlyEngine();
        ModelSpec spec = ModelResolver.Resolve("dinov2", _path, Modality.Vision);
        using CancellationTokenSource stop = new();
        int probes = 0;
        engine.HostMemoryProbe = () =>
        {
            if (++probes == cancelAt) stop.Cancel();
            return new HostMemoryReading(16L << 30, 8L << 30, 8L << 30);
        };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Vision.RunAsync(spec, Image, stop.Token));
        Assert.Equal(cancelAt, probes);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        using FileStream released = File.Open(_path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [Fact]
    public async Task ColdGpuCancellationReleasesTheMappingWithoutRejoiningTheBusyGate()
    {
        WriteSmall();
        using IDisposable settings = KnobProfileScope.Push(KnobProfile.Create("dino").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, QueuedDevice>();
        QueuedDevice device = (QueuedDevice)backend;
        device.Device = DeviceKind.Cuda(61483);
        using InferenceEngine engine = new(backend, device.Device.ToString());
        ModelSpec spec = ModelResolver.Resolve("dinov2", _path, Modality.Vision);
        using CancellationTokenSource stop = new();
        TimeSpan deadline = TimeSpan.FromSeconds(10);
        using (DeviceGate.Acquire(backend))
        {
            device.WatchColdRequest();
            Task pending = engine.Vision.RunAsync(spec, Image, stop.Token);
            await device.AtGate.Task.WaitAsync(deadline);
            Assert.False(pending.IsCompleted);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pending.WaitAsync(deadline));
            using FileStream released = File.Open(_path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        }
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    [Fact]
    public async Task StandaloneImageEncoderRefusesDetectionPromptsAndTextEmbeddings()
    {
        using InferenceEngine engine = HeaderOnlyEngine();
        ModelSpec spec = new() { Requested = "dinov2", Modality = Modality.Vision, Catalog = ModelCatalog.Find("dinov2") };
        ArgumentException detect = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Vision.RunAsync(spec, Image with { Mode = VisionMode.Detect }));
        ArgumentException prompt = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Vision.RunAsync(spec, Image with { Prompt = "query" }));
        ArgumentException text = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Embeddings.GenerateAsync(spec with { Modality = Modality.Embedding }, new EmbeddingRequest { Input = ["query"] }));
        foreach (ArgumentException error in new[] { detect, prompt, text })
            Assert.Contains("DINOv2 embeds images only", error.Message);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    private static InferenceEngine HeaderOnlyEngine(MemoryPolicy? policy = null)
    {
        IBackend backend = DispatchProxy.Create<IBackend, Dinov3ImageEmbeddingTests.HeaderOnlyDevice>();
        ((Dinov3ImageEmbeddingTests.HeaderOnlyDevice)backend).Device = DeviceKind.Cpu;
        return new InferenceEngine(backend, "cpu", new EngineOptions { Memory = policy })
        {
            HostMemoryProbe = static () => new HostMemoryReading(16L << 30, 8L << 30, 8L << 30),
        };
    }

    private long WriteSmall(bool malformed = false, DType? half = null, bool borrowedBias = false)
    {
        Dictionary<string, TensorShape> shapes = Dinov2InventoryTests.Shapes(Dinov2Preset.Small);
        if (malformed) shapes[LastBias] = new TensorShape(1);
        if (half.HasValue) shapes["embeddings.mask_token"] = new TensorShape(1, Dinov2Preset.Small.HiddenSize);
        long offset = 0;
        using FileStream file = File.Create(_path);
        file.Position = sizeof(long);
        using (Utf8JsonWriter header = new(file))
        {
            header.WriteStartObject();
            foreach ((string key, TensorShape shape) in shapes)
            {
                DType dtype = key == "embeddings.mask_token" || borrowedBias && key == LastBias ? DType.F32 : half ?? DType.F32;
                header.WriteStartObject(key);
                header.WriteString("dtype", dtype.Name);
                header.WriteStartArray("shape");
                for (int i = 0; i < shape.Rank; i++) header.WriteNumberValue(shape[i]);
                header.WriteEndArray();
                header.WriteStartArray("data_offsets");
                header.WriteNumberValue(offset);
                offset += Tensor.ComputeByteSize(shape, dtype);
                header.WriteNumberValue(offset);
                header.WriteEndArray();
                header.WriteEndObject();
            }
            header.WriteEndObject();
        }
        while (file.Position % 8 != 0) file.WriteByte((byte)' ');
        long size = file.Position;
        file.SetLength(size + offset);
        file.Position = 0;
        using BinaryWriter writer = new(file);
        writer.Write(size - sizeof(long));
        return offset;
    }

    public void Dispose() => File.Delete(_path);

    /// <summary>Signals when the request looks up the gate ordinal, without scheduling delays or a live driver.</summary>
    public class QueuedDevice : Dinov3ImageEmbeddingTests.HeaderOnlyDevice
    {
        private int _remaining;
        internal TaskCompletionSource AtGate { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        // Two CPU checks in EmbedDino, followed by DeviceGate's GPU check and ordinal lookup.
        internal void WatchColdRequest() => _remaining = 4;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device" && Interlocked.Decrement(ref _remaining) == 0)
                AtGate.TrySetResult();
            return base.Invoke(targetMethod, args);
        }
    }
}
