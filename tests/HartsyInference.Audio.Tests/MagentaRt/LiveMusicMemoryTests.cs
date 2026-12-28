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
using HartsyInference.Tests.Shared;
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
        Assert.Equal(38_191_104L, MagentaDepthformerSession.WindowBytes(config));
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
    public async Task FirstFrameRechecksTheLazyWindowsOncePerStreamBeforeTouchingTheOutput()
    {
        using MagentaTinyDepthformer fixture = new();
        string folder = Directory.CreateTempSubdirectory("magenta-first-frame-").FullName;
        try
        {
            MagentaRtLiveMusicFamily family = Install(fixture, folder);
            ModelSpec spec = new() { Modality = Modality.LiveMusic, Requested = "magenta-rt3", LocalPath = folder };
            using InferenceEngine engine = new("cpu");
            LiveMusicService service = new(engine, family);
            long room = 1L << 30;
            int reads = 0;
            engine.HostMemoryProbe = () =>
            {
                reads++;
                return new(1L << 30, room, 1L << 30);
            };
            // F32 keys and values, 2 layers, head dim 8. Three 3-head windows (4,3,5) and one 2-head window (4).
            const long windows = 2 * sizeof(float) * 2 * 8 * (3 * (4 + 3 + 5) + 2 * 4);
            AudioMemoryPlan cold = service.PreviewMemory(spec, null, VramTier.Auto).Audio!;
            Assert.Equal(windows, cold.FirstFrameHostBytes);
            Assert.Equal(0, cold.FirstFrameDeviceBytes);
            using ILiveMusicSession first = await service.OpenAsync(spec, new());
            AudioMemoryPlan warm = service.PreviewMemory(spec, null, VramTier.Auto).Audio!;
            Assert.True(warm.Cached);
            Assert.Equal(windows, warm.FirstFrameHostBytes);
            using ILiveMusicSession second = await service.OpenAsync(spec, new());
            float[] audio = new float[2 * first.FrameSamples * first.Channels];
            Array.Fill(audio, -99f);
            (long, long) pending = MemoryReservation.PendingHost();
            long before = NativeBuffer.LiveBytes;
            room = windows - 1;
            reads = 0;
            first.Generate(0, []);
            Assert.Throws<ArgumentException>(() => first.Generate(1, []));
            Assert.Equal(0, reads);
            OutOfHostMemoryException denied = Assert.Throws<OutOfHostMemoryException>(() => first.Generate(2, audio));
            Assert.Contains("first frame", denied.Message);
            Assert.Equal(windows, denied.RequiredBytes);
            Assert.Equal(room, denied.AvailableBytes);
            Assert.Equal(0, first.FramesGenerated);
            Assert.All(audio, x => Assert.Equal(-99f, x));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            Assert.Equal(pending, MemoryReservation.PendingHost());

            room = windows;
            first.Generate(2, audio);
            Assert.Equal(2, first.FramesGenerated);
            log.WriteLine($"Per stream predicted {windows} bytes, retained {NativeBuffer.LiveBytes - before} bytes.");
            Assert.Equal(before + windows, NativeBuffer.LiveBytes);
            Assert.Equal(pending, MemoryReservation.PendingHost());
            room = 0;
            reads = 0;
            float[] retry = new float[audio.Length];
            first.Generate(1, retry);
            Assert.Equal(0, reads);
            Assert.Throws<OutOfHostMemoryException>(() => second.Generate(1, retry));
            Assert.Equal(0, second.FramesGenerated);
            room = windows;
            second.Generate(1, retry);
            room = 0;
            second.Generate(1, retry.AsSpan(retry.Length / 2));
            Assert.Equal(audio, retry);
            Assert.Equal(before + 2 * windows, NativeBuffer.LiveBytes);
            Assert.Equal(pending, MemoryReservation.PendingHost());
        }
        finally { Directory.Delete(folder, recursive: true); }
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
            Assert.Equal(selector == "cuda:6" ? 0L : weights.FirstFrameCacheBytes, denied.Audio.FirstFrameHostBytes);
            Assert.Equal(weights.FirstFrameCacheBytes + weights.DeviceHistoryReserveBytes, denied.Audio.FirstFrameDeviceBytes);
            Assert.Equal(MagentaDepthformerSession.GateBytes(fixture.Config) + weights.DeviceHistoryReserveBytes,
                denied.Audio.ForwardWorkspaceBytes);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public Task CudaServicePreservesTheStreamAcrossTheFirstFrameCheckAndSweep() => CheckDeviceStream("cuda:0");

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public Task VulkanServicePreservesTheStreamAcrossTheFirstFrameCheckAndSweep() => CheckDeviceStream("vulkan:0");

    private async Task CheckDeviceStream(string device)
    {
        using MagentaTinyDepthformer fixture = new();
        string folder = Directory.CreateTempSubdirectory("magenta-device-frame-").FullName;
        try
        {
            MagentaRtLiveMusicFamily family = Install(fixture, folder);
            ModelSpec spec = new() { Modality = Modality.LiveMusic, Requested = "magenta-rt3", LocalPath = folder };
            LiveMusicRequest request = new() { Temperature = 0 };
            float[] expected;
            using (InferenceEngine cpu = new("cpu"))
            {
                using ILiveMusicSession reference = await new LiveMusicService(cpu, family).OpenAsync(spec, request);
                expected = new float[4 * reference.FrameSamples * reference.Channels];
                reference.Generate(4, expected);
            }
            using InferenceEngine engine = new(device);
            LiveMusicService service = new(engine, family);
            AudioMemoryPlan plan = service.PreviewMemory(spec, null, VramTier.Auto).Audio!;
            Assert.Equal(device, plan.Device);
            Assert.True(plan.FirstFrameDeviceBytes > 0);
            using ILiveMusicSession session = await service.OpenAsync(spec, request);
            Assert.True(engine.Backend.Device.IsGpu);
            long room = 0;
            engine.HostMemoryProbe = () => new(1L << 30, room, room);
            float[] actual = new float[expected.Length];
            (long, long) pending = MemoryReservation.PendingHost();
            if (!engine.Backend.Device.IsCuda)
            {
                Assert.Throws<OutOfHostMemoryException>(() => session.Generate(2, actual));
                Assert.Equal(0, session.FramesGenerated);
                room = plan.FirstFrameHostBytes;
            }
            session.Generate(2, actual);
            engine.Backend.FreeActivations();
            room = 0;
            session.Generate(2, actual.AsSpan(actual.Length / 2));
            Assert.Equal(4, session.FramesGenerated);
            Assert.Equal(pending, MemoryReservation.PendingHost());
            Assert.Equal(1L << 30, MemoryReservation.Available(engine.Backend.DeviceKey, 1L << 30));
            float error = expected.Zip(actual).Max(pair => MathF.Abs(pair.First - pair.Second));
            log.WriteLine($"{device} first frame host {plan.FirstFrameHostBytes}, device {plan.FirstFrameDeviceBytes}, max PCM error {error:E2}.");
            Assert.True(error <= 3f / 32768, $"PCM error {error:E2}");
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    [Fact]
    public void CudaFirstFrameRechecksDeviceStateWithoutChargingTheWeightsOrHostAgain()
    {
        const string device = "cuda:71";
        AudioLoadProfile profile = new(400, 200, 100, 0) { FirstFrameCacheBytes = 30, DeviceHistoryReserveBytes = 5 };
        LiveMusicFrameWindow window = LiveMusicFrameWindow.For(profile, gpu: true, cuda: true);
        int reads = 0;
        HostMemoryReading NoHost() => throw new InvalidOperationException();
        OutOfVramException denied = Assert.Throws<OutOfVramException>(() =>
            window.Reserve(NoHost, device, () => ++reads == 1 ? 35 : 0, default));
        Assert.Contains("first frame", denied.Message);
        Assert.Equal(35, denied.RequestedBytes);
        Assert.Equal(0, denied.AvailableBytes);
        Assert.Equal(35, MemoryReservation.Available(device, 35));
        using (window.Reserve(NoHost, device, () => 35, default))
            Assert.Equal(0, MemoryReservation.Available(device, 35));
        Assert.Equal(35, MemoryReservation.Available(device, 35));
    }

    [Fact]
    public void VulkanFirstFrameKeepsHostCommitAndDeviceReservationsAtomicOnPressureAndCancellation()
    {
        const string device = "vulkan:71";
        AudioLoadProfile profile = new(400, 200, 100, 0) { FirstFrameCacheBytes = 30, DeviceHistoryReserveBytes = 5 };
        LiveMusicFrameWindow window = LiveMusicFrameWindow.For(profile, gpu: true, cuda: false);
        (long host, long commit) = MemoryReservation.PendingHost();
        HostMemoryReading room = new(100, 0, commit + 30) { AnonymousRoomBytes = host + 30 };
        int reads = 0;
        HostMemoryReading DropCommit() => ++reads == 1 ? room : room with { AvailableCommitBytes = commit + 29 };
        OutOfHostMemoryException refused = Assert.Throws<OutOfHostMemoryException>(() =>
            window.Reserve(DropCommit, device, () => 35, default));
        Assert.Contains("commit", refused.Message);
        Assert.Equal(29L, refused.AvailableBytes);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        Assert.Equal(35, MemoryReservation.Available(device, 35));

        using CancellationTokenSource cancel = new();
        reads = 0;
        long? Device()
        {
            if (++reads == 2) cancel.Cancel();
            return 35;
        }
        Assert.Throws<OperationCanceledException>(() => window.Reserve(() => room, device, Device, cancel.Token));
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        Assert.Equal(35, MemoryReservation.Available(device, 35));
        using (window.Reserve(() => room, device, () => 35, default))
        {
            Assert.Equal((host + 30, commit + 30), MemoryReservation.PendingHost());
            Assert.Equal(0, MemoryReservation.Available(device, 35));
            Assert.Throws<OutOfHostMemoryException>(() => window.Reserve(() => room, device, () => 35, default));
        }
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        Assert.Equal(35, MemoryReservation.Available(device, 35));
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
