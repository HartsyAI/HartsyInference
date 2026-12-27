using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests.Shared;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class Da3MemoryTests
{
    private static readonly Da3HostProfile Small = new(137_248_940, 9_469_952, Da3Preset.Small);
    private static readonly HostMemoryReading Room = new(8L << 30, 4L << 30, 4L << 30);

    [Theory]
    [InlineData(1, 115_258_944, 310_343_232)]
    [InlineData(2, 230_517_888, 401_216_640)]
    [InlineData(8, 922_071_552, 946_457_088)]
    public void OneConvolutionScratchServesTheEntireBatch(int views, long tensors, long decoder)
    {
        Da3CpuProfile profile = Da3CpuProfile.Plan(Small, 64, 48, views, cached: false);
        VisionWorkspaceBudget work = profile.Work;
        Assert.Equal((504, 378, views), (work.ProcessedWidth, work.ProcessedHeight, work.Views));
        Assert.Equal(1_494_528, work.PositionBytes);
        Assert.False(work.PositionsReused);
        tensors += work.PositionBytes;
        decoder += work.PositionBytes;
        Assert.Equal(tensors, work.TensorBytes);
        Assert.Equal(decoder, work.DecoderBytes);
        Assert.Equal(decoder, work.WorkspaceBytes);
        Assert.Equal(decoder + Small.OwnedBytes, work.RequiredBytes);
        MemoryFit fit = profile.Preview(Room, new(), VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(work, fit.Host!.Vision);
        Assert.Equal(work.RequiredBytes, fit.Estimate!.PeakResidentBytes);
        Assert.Equal(Small.OwnedBytes, fit.Host.Load!.RequiredBytes);
    }

    [Theory]
    [InlineData(64, 462, 1, 232_848)] // Full im2col fits, even with a partial final block.
    [InlineData(64, 504, 1, 232_992)]
    [InlineData(64, 504, 8, 232_992)]
    [InlineData(128, 504, 8, 116_480)]
    [InlineData(256, 504, 1, 58_240)]
    public void DecoderRetainsAllViewsButOnlyOneIm2ColTile(int features, int height, int views, int columns)
    {
        Da3Preset preset = features switch { 64 => Da3Preset.Small, 128 => Da3Preset.Base, _ => Da3Preset.SingleViewLarge };
        Da3CpuProfile profile = Da3CpuProfile.Plan(new Da3HostProfile(0, 0, preset), 504, height, views, cached: true);
        VisionWorkspaceBudget work = profile.Work;
        long pixels = 504L * height;
        long common = work.TensorBytes - views * 32 * pixels * sizeof(float);
        long scratch = 9L * (features / 2) * columns * sizeof(float);
        Assert.Equal(common + scratch, work.DecoderBytes);
        Assert.Equal(work.DecoderBytes, work.RequiredBytes);

        HostMemoryReading exact = new(4L << 30, work.RequiredBytes, work.RequiredBytes);
        Assert.Equal(MemoryFitVerdict.Unknown, profile.Preview(exact, new(), VramTier.Auto).Verdict);
        Assert.Equal(MemoryFitVerdict.Infeasible, profile.Preview(exact with { AvailableCommitBytes = work.RequiredBytes - 1 },
            new(), VramTier.Auto).Verdict);
        using MemoryReservation lease = profile.Reserve(exact, new(), default);
        Assert.Equal((work.RequiredBytes, work.RequiredBytes), MemoryReservation.PendingHost());
    }

    [Fact]
    public void NarrowCustomHeadCanPeakAfterTheConvolution()
    {
        Da3HostProfile narrow = Small with { Preset = Da3Preset.Small with { Features = 32 } };
        VisionWorkspaceBudget work = Da3CpuProfile.Plan(narrow, 504, 504, 8, cached: false).Work;
        // 32 ReLU planes for eight views exceed the single image's 9*16 im2col rows.
        Assert.Equal(work.TensorBytes, work.DecoderBytes);
    }

    [Fact]
    public void SourceSizeCanDominateAndSingleViewRetainsBothDepthAndValidity()
    {
        Da3HostProfile mono = new(1_336_734_448, 0, Da3Preset.SingleViewLarge);
        VisionWorkspaceBudget work = Da3CpuProfile.Plan(mono, 12_800, 9_600, 1, false).Work;
        Assert.Equal(409_271_040L + 973 * 1024 * 4, work.DecoderBytes);
        Assert.Equal(12_800L * 9_600 * 15 + 504 * 378 * 12 + 973 * 1024 * 4, work.OutputBytes);
        Assert.Equal(work.OutputBytes, work.RequiredBytes);
        Assert.Equal("source-size preview", work.Phase);
        Assert.Throws<NotSupportedException>(() => Da3CpuProfile.Plan(mono, 64, 48, 2, true));
        Assert.Throws<ArgumentException>(() => Da3CpuProfile.Plan(Small, 504, 1, 1, false));
        Assert.Throws<ArgumentException>(() => Da3CpuProfile.Plan(Small, 64, 48, 9, false));
        Assert.Throws<ArgumentException>(() => Da3CpuProfile.Plan(Small, int.MaxValue, int.MaxValue, 1, true));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CapIncludesWarmWeightsAndLiveBudgetOnlyCountsIncrements(bool cached)
    {
        Da3CpuProfile profile = Da3CpuProfile.Plan(Small, 64, 48, 2, cached, (36, 27));
        Assert.Equal(cached, profile.Work.PositionsReused);
        Assert.False(Da3CpuProfile.Plan(Small, 48, 64, 2, cached, (36, 27)).Work.PositionsReused);
        long bytes = profile.Work.RequiredBytes;
        HostMemoryReading exact = new(4L << 30, bytes, bytes);
        MemoryPolicy tiny = new() { RamLimit = "412181119" };
        MemoryFit denied = profile.Preview(exact, tiny, VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
        OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(exact, tiny, default));
        Assert.Equal(412_181_120, failure.RequiredBytes);
        Assert.Equal(denied.Reason, failure.Message);
        Assert.Contains("depth decoding", denied.Reason);
        Assert.Throws<NotSupportedException>(() => profile.Reserve(exact, new() { RamLimit = "2GiB" }, default));
        Assert.Throws<OperationCanceledException>(() => profile.Reserve(exact, new(), new CancellationToken(true)));
        using (MemoryReservation lease = profile.Reserve(exact, new(), default))
        {
            Assert.Equal((bytes, bytes), MemoryReservation.PendingHost());
            MemoryFit competing = profile.Preview(exact, new(), VramTier.Auto);
            Assert.True(competing.Host!.Load!.BlockedByReservation);
            Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(exact, new(), default));
            long work = profile.Work.WorkspaceBytes;
            Assert.Throws<OutOfHostMemoryException>(() => profile.RecheckForward(lease, new(4L << 30, work, work - 1)));
            Assert.Equal((work, work), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task ASecondReadingCanStopTheForwardAndFreeMemoryAllowsReload()
    {
        const string id = "da3-s";
        ModelSpec spec = new() { Requested = id, LocalPath = Da3RandomWeights.SmallCheckpoint(), Catalog = ModelCatalog.Find(id), Modality = Modality.Vision };
        using InferenceEngine engine = new("cpu");
        ImageData image = new() { Rgb = new byte[144 * 4 * 3], Width = 144, Height = 4 };
        VisionRequest request = new() { Image = image, Mode = VisionMode.Depth };
        int reads = 0;
        engine.HostMemoryProbe = () => ++reads == 1 ? Room : Room with { AvailableCommitBytes = 0 };
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Vision.RunAsync(spec, request));
        Assert.Equal(2, reads);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

        engine.HostMemoryProbe = () => Room;
        VisionResult cold = await engine.Vision.RunAsync(spec, request);
        Assert.Equal(1, engine.VisionInternal.CachedModelCount);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Vision.RunAsync(spec,
            request with { Memory = new MemoryPolicy { RamLimit = "1", Retention = "unload" } }));
        Assert.Equal(1, engine.VisionInternal.CachedModelCount);
        engine.FreeMemory();
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        VisionResult reloaded = await engine.Vision.RunAsync(spec, request with { Memory = new MemoryPolicy { Retention = "unload" } });
        Assert.Equal(cold.DepthMap!.Values.Data, reloaded.DepthMap!.Values.Data);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task ChangingTheInputListAfterAdmissionCannotBypassTheViewBudget()
    {
        const string id = "da3-s";
        ModelSpec spec = new() { Requested = id, LocalPath = Da3RandomWeights.SmallCheckpoint(), Catalog = ModelCatalog.Find(id), Modality = Modality.Vision };
        using InferenceEngine engine = new("cpu");
        ImageData image = new() { Rgb = new byte[144 * 4 * 3], Width = 144, Height = 4 };
        List<ImageData> images = [image, image];
        using ManualResetEventSlim resume = new();
        TaskCompletionSource reached = new(TaskCreationOptions.RunContinuationsAsynchronously);
        engine.HostMemoryProbe = () =>
        {
            reached.TrySetResult();
            if (!resume.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException();
            return Room;
        };
        VisionBatchRequest request = new() { Images = images, Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views };
        Task<VisionResult> running = engine.Vision.RunViewsAsync(spec, request);
        try
        {
            await reached.Task.WaitAsync(TimeSpan.FromSeconds(15));
            images.Clear();
            using CancellationTokenSource cancel = new();
            Task<VisionResult> queued = engine.Vision.RunAsync(spec, new VisionRequest { Mode = VisionMode.Depth, Image = image }, cancel.Token);
            cancel.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queued.WaitAsync(TimeSpan.FromSeconds(10)));
        }
        finally { resume.Set(); }
        Assert.Equal(2, (await running).Views!.Count);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void MappingPressureIsPhysicalAndReclaimablePagesDoNotBuyCommit()
    {
        Da3CpuProfile profile = Da3CpuProfile.Plan(Small, 64, 48, 1, false);
        long bytes = profile.Work.RequiredBytes;
        HostMemoryReading machine = new(4L << 30, 0, bytes) { AnonymousRoomBytes = bytes };
        using (MemoryReservation lease = profile.Reserve(machine, new() { RamReserve = "0" }, default))
            Assert.Equal((bytes, bytes), MemoryReservation.PendingHost());
        Assert.Contains("Available RAM is unknown", profile.Preview(default, new(), VramTier.Auto).Reason);
        MemoryPolicy storage = new() { StorageOffload = "off" };
        Assert.Equal(bytes + Small.MappedBytes,
            Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(machine, storage, default)).RequiredBytes);
        machine = machine with { AvailableBytes = bytes + Small.MappedBytes };
        Assert.Equal(MemoryFitVerdict.Unknown, profile.Preview(machine, storage, VramTier.Auto).Verdict);
        Assert.Throws<NotSupportedException>(() => profile.Reserve(machine, storage, default));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }
}
