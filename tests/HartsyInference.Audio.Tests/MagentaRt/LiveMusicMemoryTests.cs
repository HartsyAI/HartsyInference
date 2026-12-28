using System.Reflection;
using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Audio.LiveMusic;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

[Collection(nameof(SpectroStreamCounters))]
public sealed class LiveMusicMemoryTests(ITestOutputHelper log)
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RejectedSecondCodebookReleasesThePreviousEmbedding(bool cancel)
    {
        using MagentaTinyDepthformer fixture = new();
        using MagentaDepthformer model = fixture.Model(widen: true);
        using CpuBackend backend = new();
        long before = NativeBuffer.LiveBytes;
        using (MagentaDepthformerSession session = model.CreateSession())
        {
            int picks = 0;
            int Pick(int q, Tensor logits)
            {
                picks++;
                if (q == 0) return 0;
                if (cancel) throw new OperationCanceledException();
                return fixture.Config.CodebookSize;
            }

            void Step() => model.Step(backend, session, fixture.Frames.AsSpan(0, fixture.Config.InputChannels), Pick);
            if (cancel) Assert.Throws<OperationCanceledException>(Step);
            else Assert.Throws<InvalidOperationException>(Step);
            Assert.Equal(2, picks);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public async Task TinyColdAndConcurrentOpenOwnExactlyOneTrunkAndTwoHistories()
    {
        using MagentaTinyDepthformer fixture = new();
        string folder = Directory.CreateTempSubdirectory("magenta-counters-").FullName;
        try { await CheckOpenAndRelease(Install(fixture, folder), folder); }
        finally { Directory.Delete(folder, recursive: true); }
    }

    /// <summary>Open and release the installed base checkpoint on CPU without requesting audio or style assets.</summary>
    [RealWeightsFact("MAGENTA_RT3_DIR")]
    [Trait("Category", "Integration")]
    public async Task InstalledColdAndConcurrentOpenOwnExactlyOneTrunkAndTwoHistories() =>
        await CheckOpenAndRelease(new MagentaRtLiveMusicFamily(), RealWeightsFactAttribute.Resource("MAGENTA_RT3_DIR"));

    private async Task CheckOpenAndRelease(MagentaRtLiveMusicFamily family, string folder)
    {
        ModelSpec spec = new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic, LocalPath = folder };
        long mapped = new FileInfo(Path.Combine(folder, "checkpoints", "mrt3_base.safetensors")).Length;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long baseline = NativeBuffer.LiveBytes, mappings = MmapHandle.LiveMappedBytes;
        (long Host, long Commit) pending = MemoryReservation.PendingHost();
        using (InferenceEngine engine = new("cpu"))
        {
            LiveMusicService service = new(engine, family);
            MemoryFit cold = service.PreviewMemory(spec, null, VramTier.Auto);
            Assert.True(cold.Audio is { Cached: false } && cold.Verdict == MemoryFitVerdict.Unknown, cold.Reason);
            long weights = cold.Audio!.MaterializedBytes;
            long history = cold.Audio.ForwardWorkspaceBytes;
            Assert.Equal(mappings, MmapHandle.LiveMappedBytes);
            using (ILiveMusicSession first = await service.OpenAsync(spec, new()))
            {
                log.WriteLine($"Cold predicted weights {weights}, stream {history}, measured native {NativeBuffer.LiveBytes - baseline}, mapped {MmapHandle.LiveMappedBytes - mappings}.");
                Assert.Equal(baseline + weights + history, NativeBuffer.LiveBytes);
                Assert.Equal(mappings + mapped, MmapHandle.LiveMappedBytes);
                MemoryFit warm = service.PreviewMemory(spec, null, VramTier.Auto);
                Assert.True(warm.Audio!.Cached);
                Assert.Equal(history, warm.Audio.RequiredHostBytes);
                using ILiveMusicSession second = await service.OpenAsync(spec, new());
                log.WriteLine($"Two streams measured native {NativeBuffer.LiveBytes - baseline}, mapped {MmapHandle.LiveMappedBytes - mappings}.");
                Assert.Equal(baseline + weights + 2 * history, NativeBuffer.LiveBytes);
                Assert.Equal(mappings + mapped, MmapHandle.LiveMappedBytes);
                Assert.Equal(pending, MemoryReservation.PendingHost());
            }
            Assert.Equal(baseline + weights, NativeBuffer.LiveBytes);
        }
        Assert.Equal(baseline, NativeBuffer.LiveBytes);
        Assert.Equal(mappings, MmapHandle.LiveMappedBytes);
        Assert.Equal(pending, MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false, 8930746368L, 8933182296L)]
    [InlineData(true, 4760693592L, 4467809112L)]
    public void BaseHeaderPricesKernelsAndHostTablesAtTheirExecutedWidth(bool half, long owned, long preload)
    {
        MagentaDepthformerConfig config = MagentaDepthformerConfig.Base;
        Dictionary<string, SafeTensorDescriptor> tensors = [];
        foreach ((string key, long[] dimensions) in MagentaDepthformerCheckpoint.ExpectedShapes(config))
        {
            TensorShape shape = new(dimensions);
            DType dtype = half ? DType.BF16 : DType.F32;
            tensors.Add(key, new SafeTensorDescriptor
            {
                Name = key, Shape = shape, DType = dtype, DataOffset = 0, ByteLength = Tensor.ComputeByteSize(shape, dtype),
            });
        }
        Assert.Equal((owned, preload), MagentaDepthformerCheckpoint.WeightBytes(config, tensors));
        string table = MagentaDepthformerCheckpoint.StyleTable;
        tensors.Remove(table);
        Assert.Throws<InvalidDataException>(() => MagentaDepthformerCheckpoint.WeightBytes(config, tensors));
    }

    [Fact]
    public void TinyDepthformerHeaderMatchesRetainedNativeBytesAndPreload()
    {
        using MagentaTinyDepthformer fixture = new();
        SafeTensorHeader header = SafeTensorHeaderReader.Read(fixture.WeightsPath);
        (long owned, long preload) = MagentaDepthformerCheckpoint.WeightBytes(fixture.Config, header.Tensors);
        long before = NativeBuffer.LiveBytes;
        using (MagentaDepthformer model = MagentaDepthformer.Open(fixture.WeightsPath, fixture.Config))
        {
            Assert.Equal(before + owned, NativeBuffer.LiveBytes);
            Assert.Equal(preload, model.EnumerateWeights().Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType)));
            using MagentaDepthformerSession session = model.CreateSession();
            Assert.Equal(before + owned + MagentaDepthformerSession.GateBytes(fixture.Config), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    private static MagentaRtLiveMusicFamily Install(MagentaTinyDepthformer fixture, string folder)
    {
        string trunk = Directory.CreateDirectory(Path.Combine(folder, "checkpoints")).FullName;
        string decoder = Directory.CreateDirectory(Path.Combine(folder, "resources", "spectrostream")).FullName;
        File.Copy(fixture.WeightsPath, Path.Combine(trunk, "mrt3_base.safetensors"));
        File.Copy(SpectroStreamFixtures.TinyWeights, Path.Combine(decoder, "decoder.safetensors"));
        return new MagentaRtLiveMusicFamily(fixture.Config, SpectroStreamFixtures.Tiny with { RvqTruncation = 4 },
            MagentaTinySessionRun.Options(0));
    }

    [Fact]
    public async Task RealLoaderReacquiresEachStreamsHistoryAndRefusesOneByteShortBeforeAllocating()
    {
        using MagentaTinyDepthformer fixture = new();
        string folder = Directory.CreateTempSubdirectory("magenta-admission-").FullName;
        try
        {
            SpectroStreamConfig config = SpectroStreamFixtures.Tiny with { RvqTruncation = 4 };
            MagentaRtLiveMusicFamily family = Install(fixture, folder);
            ModelSpec spec = new() { Modality = Modality.LiveMusic, Requested = "magenta-rt3", LocalPath = folder };
            using InferenceEngine engine = new("cpu");
            LiveMusicService service = new(engine, family);
            AudioLoadProfile weights = family.ReadProfile(folder);
            long gates = MagentaDepthformerSession.GateBytes(fixture.Config);
            long history = SpectroStreamDecoder.HistoryBytes(config) + gates;
            Assert.Equal(history, weights.RequiredHostBytes(true));
            Assert.Equal(history - gates, weights.DeviceHistoryReserveBytes);
            Assert.True(history > 0);
            long required = weights.RequiredHostBytes(false);
            Assert.Equal(checked(weights.MaterializedBytes + Math.Max(history, weights.LoadScratchBytes)), required);
            long room = required - 1;
            engine.HostMemoryProbe = () => new(2 * required, room, 2 * required);
            MemoryFit Preview() => service.PreviewMemory(spec, null, VramTier.Auto);
            (long Host, long Commit) pending = MemoryReservation.PendingHost();
            MemoryFit denied = Preview();
            Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
            Assert.Equal(required, denied.Audio!.RequiredHostBytes);
            Assert.Equal(new FileInfo(fixture.WeightsPath).Length + new FileInfo(SpectroStreamFixtures.TinyWeights).Length, denied.Audio.ColdMappedBytes);
            await Assert.ThrowsAsync<OutOfHostMemoryException>(() => service.OpenAsync(spec, new()));
            Assert.Equal(pending, MemoryReservation.PendingHost());
            Assert.False(Preview().Audio!.Cached);

            room = required;
            Assert.Equal(MemoryFitVerdict.Unknown, Preview().Verdict);
            using ILiveMusicSession first = await service.OpenAsync(spec, new());
            Assert.Equal(pending, MemoryReservation.PendingHost());
            room = history - 1;
            MemoryFit warm = Preview();
            Assert.True(warm.Audio!.Cached);
            Assert.Equal(history, warm.Audio.RequiredHostBytes);
            Assert.Equal(MemoryFitVerdict.Infeasible, warm.Verdict);
            await Assert.ThrowsAsync<OutOfHostMemoryException>(() => service.OpenAsync(spec, new()));
            Assert.Equal(pending, MemoryReservation.PendingHost());
            room = history;
            ModelSpec directory = spec with { LocalPath = folder + Path.DirectorySeparatorChar };
            ModelSpec catalog = spec with { LocalPath = Path.Combine(folder, "checkpoints", "mrt3_base.safetensors") };
            Assert.True(service.PreviewMemory(catalog, null, VramTier.Auto).Audio!.Cached);
            using ILiveMusicSession second = await service.OpenAsync(directory, new());
            Assert.Equal(first.FrameSamples, second.FrameSamples);
            Assert.Equal(pending, MemoryReservation.PendingHost());
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    [Theory]
    [InlineData("cuda:6")]
    [InlineData("vulkan:6")]
    public void DeviceOpeningStillNeedsHostStorageForEveryFilledHistoryAndTail(string selector)
    {
        using MagentaTinyDepthformer fixture = new();
        string folder = Directory.CreateTempSubdirectory("magenta-device-host-").FullName;
        try
        {
            MagentaRtLiveMusicFamily family = Install(fixture, folder);
            AudioLoadProfile weights = family.ReadProfile(folder);
            long required = weights.RequiredHostBytes(false);
            using InferenceEngine engine = new(selector) { HostMemoryProbe = () => new(2 * required, required - 1, 2 * required) };
            LiveMusicService service = new(engine, family);
            ModelSpec spec = new() { Modality = Modality.LiveMusic, Requested = "magenta-rt3", LocalPath = folder };
            MemoryFit denied = service.PreviewMemory(spec, null, VramTier.Auto);
            Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
            Assert.Equal(required, denied.Audio!.RequiredHostBytes);
            Assert.Equal(MagentaDepthformerSession.GateBytes(fixture.Config) + weights.DeviceHistoryReserveBytes,
                denied.Audio.ForwardWorkspaceBytes);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    public class PartialUpload : DispatchProxy
    {
        public HashSet<Tensor> Resident { get; } = [];
        public bool Fail { get; set; }
        public int Releases { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            IEnumerable<Tensor> weights = (IEnumerable<Tensor>)args![0]!;
            switch (targetMethod?.Name)
            {
                case nameof(IBackend.PreloadWeights):
                    foreach (Tensor weight in weights)
                    {
                        Resident.Add(weight);
                        if (Fail) throw new OutOfMemoryException();
                    }
                    break;
                case nameof(IBackend.FreeWeights):
                    Releases++;
                    Resident.ExceptWith(weights);
                    break;
                default: throw new NotSupportedException(targetMethod?.Name);
            }
            return null;
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FailedUploadOrCancelledPublicationReleasesOnlyThisRunner(bool duringUpload)
    {
        using MagentaTinyDepthformer fixture = new();
        string folder = Directory.CreateTempSubdirectory("magenta-upload-").FullName;
        try
        {
            MagentaRtLiveMusicFamily family = Install(fixture, folder);
            IBackend backend = DispatchProxy.Create<IBackend, PartialUpload>();
            PartialUpload proxy = (PartialUpload)backend;
            proxy.Fail = duringUpload;
            using Tensor pinned = new(new TensorShape(1), DType.F32);
            proxy.Resident.Add(pinned);
            using CancellationTokenSource source = new();
            long before = NativeBuffer.LiveBytes;
            using AudioHostWindow window = new(() => new(1L << 30, 1L << 30, 1L << 30), static profile => profile, supportsGpu: true);
            window.Begin(family.ReadProfile(folder), false, null, source.Token);
            if (duringUpload)
                Assert.Throws<OutOfMemoryException>(() => family.Load(folder, backend, window));
            else
            {
                ILiveMusicRunner loaded = family.Load(folder, backend, window);
                Assert.True(proxy.Resident.Count > 1);
                source.Cancel();
                Assert.Throws<OperationCanceledException>(() => window.BeforePublish(loaded));
            }
            Assert.Equal(1, proxy.Releases);
            Assert.Same(pinned, Assert.Single(proxy.Resident));
            Assert.Equal(before, NativeBuffer.LiveBytes);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task GpuLeaseCannotPromiseNoCpuComputationEvenWithoutAnInitialPrompt(bool server)
    {
        MemoryPolicy deny = new() { CpuCompute = "off" };
        using InferenceEngine engine = new("cuda:6", server ? new EngineOptions { Memory = deny } : null);
        ModelSpec spec = new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic };
        LiveMusicRequest request = new() { Memory = server ? null : deny, Prompt = server ? "test" : null };
        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => engine.LiveMusic.Validate(spec, request));
        Assert.Contains("CPU computation", refused.Message);
        Assert.Equal(refused.Message, (await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.LiveMusic.OpenAsync(spec, request))).Message);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Memory = request.Memory });
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Equal(refused.Message, preview.Reason);
    }

    [Fact]
    public async Task InvalidControlsFailBeforeEvenResolvingTheCheckpoint()
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic };
        foreach (LiveMusicRequest request in new LiveMusicRequest[]
        {
            new() { Temperature = -1 }, new() { TopK = 0 }, new() { StyleTokens = [int.MaxValue] },
        })
        {
            ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() => engine.LiveMusic.Validate(spec, request));
            Assert.Equal(error.ParamName, (await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
                engine.LiveMusic.OpenAsync(spec, request))).ParamName);
        }
    }

    [Theory]
    [InlineData("unload")]
    [InlineData("prefetch")]
    [InlineData("split")]
    [InlineData("cap")]
    public async Task UnsupportedLeasePolicyFailsBeforePathResolution(string selection)
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic };
        MemoryPolicy policy = selection switch
        {
            "unload" => new() { Retention = "unload" },
            "prefetch" => new() { Prefetch = "on" },
            "split" => new() { Mode = "split" },
            _ => new() { RamLimit = "1GiB" },
        };
        LiveMusicRequest request = new() { Memory = policy };
        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => engine.LiveMusic.Validate(spec, request));
        NotSupportedException opened = await Assert.ThrowsAsync<NotSupportedException>(() => engine.LiveMusic.OpenAsync(spec, request));
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Memory = policy });
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Equal(refused.Message, preview.Reason);
        Assert.Equal(refused.Message, opened.Message);
    }
}
