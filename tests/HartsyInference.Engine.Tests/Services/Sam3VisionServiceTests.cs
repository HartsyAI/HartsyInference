using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.Segmentation;
using HartsyInference.Vision.Segmentation.Sam3;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Exercise the standalone SAM 3 route and its process-wide reservations without opening real weights.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class Sam3VisionServiceTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("sam3-").FullName;
    private readonly InferenceEngine _engine = new("cpu") { HostMemoryProbe = () => Room };
    private readonly List<Runner> _loaded = [];
    private static HostMemoryReading Room => new(1L << 30, 1L << 29, 1L << 29);
    private static HostMemoryReading Full => new(1L << 30, 0, 0);
    private static VisionRequest Work => new()
    {
        Mode = VisionMode.Segment,
        Prompt = "red square",
        Image = new ImageData { Width = 2, Height = 1, Rgb = [255, 0, 0, 0, 0, 255] },
    };

    private ModelSpec Local()
    {
        string path = Path.Combine(_directory, "sam3.pt");
        File.WriteAllBytes(path, [1]);
        _engine.VisionInternal.Sam3Header = _ => null;
        _engine.VisionInternal.Sam3Loader = (config, file) =>
        {
            Assert.Equal(path, file);
            Assert.Equal(1008, config.ImageSize);
            Assert.Equal(288, config.MaskResolution);
            Runner runner = new(config.ScoreThreshold);
            _loaded.Add(runner);
            return runner;
        };
        return ModelResolver.Resolve("sam3", _directory, Modality.Vision);
    }

    [Fact]
    public async Task DirectoryAndCanonicalFileReuseDefaultsAndReturnPairedMasksAndBoxes()
    {
        ModelSpec spec = Local();
        Assert.True(spec.Catalog!.CliDrivable);
        VisionResult result = await _engine.Vision.RunAsync(spec, Work);
        ImageData mask = Assert.Single(result.Masks!);
        Assert.Equal((2, 1), (mask.Width, mask.Height));
        Assert.Equal(new byte[] { 255, 255, 255, 0, 0, 0 }, mask.Rgb);
        Detection box = Assert.Single(result.Detections!);
        Assert.Equal("red square", box.Label);
        Assert.Equal(0.9f, (float)box.Score);
        Assert.Equal((0, 0, 1, 1), (box.X, box.Y, box.Width, box.Height));
        Runner runner = Assert.Single(_loaded);
        Assert.Equal(0.25f, runner.Threshold);
        Assert.Throws<ObjectDisposedException>(() => runner.Input!.AsReadOnlySpan<float>().ToArray());

        ModelSpec file = ModelResolver.Resolve(Path.Combine(_directory, "sam3.pt"), null, Modality.Vision);
        runner.Empty = true;
        VisionResult empty = await _engine.Vision.RunAsync(file, Work);
        Assert.Empty(empty.Masks!);
        Assert.Empty(empty.Detections!);
        Assert.Equal(2, runner.Calls);
        Assert.Single(_loaded);
        Assert.Equal(1, _engine.VisionInternal.CachedModelCount);
        _engine.FreeMemory();
        Assert.Equal(1, runner.Releases);
        Assert.Equal(0, _engine.VisionInternal.CachedModelCount);
    }

    [Fact]
    public async Task RejectsWrongOperationMissingPromptAndUnsupportedLimitBeforeLoading()
    {
        ModelSpec spec = Local();
        await Assert.ThrowsAsync<ArgumentException>(() => _engine.Vision.RunAsync(spec, Work with { Mode = VisionMode.Embed }));
        await Assert.ThrowsAsync<ArgumentException>(() => _engine.Vision.RunAsync(spec, Work with { Prompt = " " }));
        await Assert.ThrowsAsync<FileNotFoundException>(() => _engine.Vision.RunAsync(spec with { LocalPath = null }, Work));
        await Assert.ThrowsAsync<ArgumentException>(() => _engine.Vision.RunAsync(spec, Work with { Memory = new() { CpuCompute = "off" } }));
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, Work with { Memory = new() { RamLimit = "1MiB" } }));
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Vision.RunAsync(spec, Work with { Memory = new() { RamLimit = "1GiB" } }));
        ModelSpec file = ModelResolver.Resolve(Path.Combine(_directory, "sam3.pt"), null, Modality.Vision);
        MemoryEstimateRequest preview = new(2, 1) { Memory = new() { Retention = "unload" } };
        MemoryFit fit = await _engine.MemoryEstimation.AssessAsync(file, preview);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        await Assert.ThrowsAsync<ArgumentException>(() => _engine.MemoryEstimation.AssessAsync(file, preview with { Batch = 2 }));
        Assert.Empty(_loaded);
    }

    [Fact]
    public async Task AutoExecutesOnCpuAndPreservesForcedConstraints()
    {
        ModelSpec spec = Local();
        using InferenceEngine auto = new("auto") { HostMemoryProbe = () => Room };
        auto.VisionInternal.Sam3Loader = _engine.VisionInternal.Sam3Loader;
        auto.VisionInternal.Sam3Header = _engine.VisionInternal.Sam3Header;
        MemoryEstimateRequest work = new(2, 1) { Memory = new() { RamLimit = "1MiB" } };
        MemoryFit fit = await auto.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal((2L + 2 * 1008 * 1008) * 12, fit.Estimate!.PeakResidentBytes);
        Assert.Null(fit.Host!.Load);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => auto.Vision.RunAsync(spec, Work with { Memory = work.Memory }));
        await Assert.ThrowsAsync<ArgumentException>(() => auto.Vision.RunAsync(spec, Work with { Memory = new() { CpuFallback = "off" } }));
        using InferenceEngine gpu = new("cuda:0");
        await Assert.ThrowsAsync<NotSupportedException>(() => gpu.Vision.RunAsync(spec, Work));
        Assert.Empty(_loaded);
        await auto.Vision.RunAsync(spec, Work);
        Assert.Equal(1, Assert.Single(_loaded).Calls);
    }

    [Fact]
    public void ChangingTheBlobBehindASnapshotInvalidatesEvenIdenticalSizesAndTimestamps()
    {
        string link = Path.Combine(_directory, "sam3.pt");
        string first = Path.Combine(_directory, "first");
        string second = Path.Combine(_directory, "second");
        File.WriteAllBytes(first, [1]);
        File.WriteAllBytes(second, [2]);
        File.SetLastWriteTimeUtc(second, File.GetLastWriteTimeUtc(first));
        string target = first;
        string? Link(string path) => path == link ? Path.GetFileName(target) : null;

        VisionCheckpointStamp original = VisionCheckpointStamp.Read(link, Link);
        Assert.Equal(1, original.Length);
        target = second;
        VisionCheckpointStamp changed = VisionCheckpointStamp.Read(link, Link);
        Assert.Equal(original.Length, changed.Length);
        Assert.Equal(original.Written, changed.Written);
        Assert.NotEqual(original, changed);
        File.WriteAllBytes(second, [2, 3, 4]);
        Assert.Equal(3, VisionCheckpointStamp.Read(link, Link).Length);
    }

    [SymbolicLinkFact]
    public async Task ReplacingTheTargetBehindAnUnchangedLinkInvalidatesBothPreviewAndExecution()
    {
        ModelSpec spec = Local();
        string path = Path.Combine(_directory, "sam3.pt");
        string target = Path.Combine(_directory, "blob");
        File.Move(path, target);
        File.CreateSymbolicLink(path, target);
        _engine.VisionInternal.Sam3Header = _ => new Sam3MemoryProfile(100, 0, 0, 100, 0);
        MemoryEstimateRequest work = new(2, 1);
        await _engine.Vision.RunAsync(spec, Work);
        Runner first = Assert.Single(_loaded);
        Assert.True((await _engine.MemoryEstimation.AssessAsync(spec, work)).Host!.Load!.Cached);

        File.WriteAllBytes(target, [2, 3, 4]);
        Assert.False((await _engine.MemoryEstimation.AssessAsync(spec, work)).Host!.Load!.Cached);
        Assert.Equal(0, first.Releases);
        await _engine.Vision.RunAsync(spec, Work);
        Assert.Equal(1, first.Releases);
        Assert.Equal(2, _loaded.Count);
        Assert.True((await _engine.MemoryEstimation.AssessAsync(spec, work)).Host!.Load!.Cached);
    }

    [Fact]
    public async Task CheckpointChangedDuringConstructionReleasesTheColdRunnerBeforeForward()
    {
        ModelSpec spec = Local();
        Func<Sam3Config, string, ITextGroundedSegmenter> loader = _engine.VisionInternal.Sam3Loader;
        _engine.VisionInternal.Sam3Loader = (config, path) =>
        {
            ITextGroundedSegmenter runner = loader(config, path);
            File.WriteAllBytes(path, [2, 3, 4]);
            return runner;
        };
        await Assert.ThrowsAsync<IOException>(() => _engine.Vision.RunAsync(spec, Work));
        Runner abandoned = Assert.Single(_loaded);
        Assert.Equal(0, abandoned.Calls);
        Assert.Equal(1, abandoned.Releases);
        _engine.VisionInternal.Sam3Loader = loader;
        await _engine.Vision.RunAsync(spec, Work);
        Assert.Equal(2, _loaded.Count);
    }

    [Fact]
    public async Task PreviewMatchesTheLoadedThresholdWithoutReplacingTheRunner()
    {
        ModelSpec spec = Local();
        _engine.VisionInternal.Sam3Header = _ => new Sam3MemoryProfile(100, 0, 0, 100, 0);
        _engine.HostMemoryProbe = () => Room;
        await _engine.Vision.RunAsync(spec, Work with { Threshold = 0.6 });
        MemoryEstimateRequest work = new(2, 1);
        MemoryFit other = await _engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.False(other.Host!.Load!.Cached);
        Assert.Contains("0.25", other.Reason);
        MemoryFit same = await _engine.MemoryEstimation.AssessAsync(spec, work with { Threshold = 0.6 });
        Assert.True(same.Host!.Load!.Cached);
        Assert.DoesNotContain("0.25", same.Reason);
        await Assert.ThrowsAsync<ArgumentException>(() => _engine.MemoryEstimation.AssessAsync(spec, work with { Threshold = double.NaN }));
        Assert.Equal(0, Assert.Single(_loaded).Releases);
    }

    [Fact]
    public async Task ColdClaimsIncludePrivateWeightsAndWarmCapsStillCountThem()
    {
        ModelSpec spec = Local();
        Sam3MemoryProfile profile = new(100_000_000, 20_000_000, 5_308_416, 100_000_000, 0);
        _engine.VisionInternal.Sam3Header = _ => profile;
        MemoryEstimateRequest work = new(2, 1);
        long input = (2L + 2 * 1008 * 1008) * 12;
        long required = profile.RetainedBytes + input;
        _engine.HostMemoryProbe = () => Room with { AvailableCommitBytes = required - 1 };
        MemoryFit cold = await _engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, cold.Verdict);
        Assert.Equal(required, cold.Estimate!.PeakResidentBytes);
        Assert.Equal(profile.RetainedBytes, cold.Host!.Load!.CommitBytes);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, Work));
        Assert.Equal(required, error.RequiredBytes);
        Assert.Empty(_loaded);

        _engine.HostMemoryProbe = () => Room with { AvailableBytes = required };
        await _engine.Vision.RunAsync(spec, Work);
        _engine.VisionInternal.Sam3Header = _ => throw new InvalidOperationException("Unexpected warm metadata read.");
        _engine.HostMemoryProbe = () => Room with { AvailableBytes = input - 1 };
        MemoryFit shortfall = await _engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, shortfall.Verdict);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, Work));
        Assert.Equal(1, Assert.Single(_loaded).Calls);
        _engine.HostMemoryProbe = () => Room with { AvailableBytes = input, AvailableCommitBytes = input };
        MemoryFit warm = await _engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Unknown, warm.Verdict);
        Assert.True(warm.Host!.Load!.Cached);
        Assert.Equal(0, warm.Host.Load.RequiredBytes);
        Assert.Equal(required, warm.Estimate!.PeakResidentBytes);
        await _engine.Vision.RunAsync(spec, Work);
        MemoryPolicy tight = new() { RamLimit = "64MiB" };
        MemoryFit refused = await _engine.MemoryEstimation.AssessAsync(spec, work with { Memory = tight });
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, Work with { Memory = tight }));
        Assert.Equal(2, Assert.Single(_loaded).Calls);
        Assert.Equal(0, _loaded[0].Releases);
    }

    [Fact]
    public async Task RefusedAdmissionPreservesWarmEntryUntilExplicitUnload()
    {
        ModelSpec spec = Local();
        (long, long) pending = MemoryReservation.PendingHost();
        await _engine.Vision.RunAsync(spec, Work);
        Runner runner = Assert.Single(_loaded);
        VisionRequest unload = Work with { Memory = new() { Retention = "unload" } };
        _engine.HostMemoryProbe = () => Full;
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, unload with { Threshold = 0.5 }));
        int probes = 0;
        _engine.HostMemoryProbe = () => ++probes <= 2 ? Room : Full; // Fail at output packing.
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, unload));
        Assert.Equal(0, runner.Releases);
        Assert.Equal(2, runner.Calls);
        _engine.HostMemoryProbe = () => Room;
        await _engine.Vision.RunAsync(spec, unload);
        Assert.Single(_loaded);
        Assert.Equal(3, runner.Calls);
        Assert.Equal(1, runner.Releases);
        Assert.Equal(0, _engine.VisionInternal.CachedModelCount);
        Assert.Equal(pending, MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(100_000_000)]
    [InlineData(200_000_000)]
    public async Task LoadedWeightsAndReorderScratchLeaveOnlyPreprocessingPending(long archivePeak)
    {
        ModelSpec spec = Local();
        Sam3MemoryProfile profile = new(100_000_000, 20_000_000, 5_308_416, archivePeak, 0);
        _engine.VisionInternal.Sam3Header = _ => profile;
        const long workspace = 2L * 1008 * 1008 * 3 * sizeof(float);
        long cold = Math.Max(archivePeak, profile.RetainedBytes + workspace);
        (long host, long commit) = MemoryReservation.PendingHost();
        int loads = 0, forwards = 0;
        _engine.VisionInternal.Sam3Loader = (config, _) =>
        {
            loads++;
            Assert.Equal((host + cold, commit + cold), MemoryReservation.PendingHost());
            return new Runner(config.ScoreThreshold)
            {
                DuringForward = () =>
                {
                    forwards++;
                    Assert.Equal((host + workspace, commit + workspace), MemoryReservation.PendingHost());
                    // A second job sees room net of live tensors. Only preprocessing is still pending.
                    using MemoryReservation other = MemoryReservation.AcquireHost(
                        new HostMemoryReading(1L << 30, host + workspace + 1, commit + workspace + 1), 1, CancellationToken.None);
                    Assert.Throws<OutOfHostMemoryException>(() => MemoryReservation.AcquireHost(
                        new HostMemoryReading(1L << 30, host + workspace + 1, commit + workspace + 1), 1, CancellationToken.None));
                },
            };
        };
        await _engine.Vision.RunAsync(spec, Work);
        await _engine.Vision.RunAsync(spec, Work);
        Assert.Equal(1, loads);
        Assert.Equal(2, forwards);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task LostCommitDuringLoadRejectsBeforeForwardAndReleasesTheColdRunner()
    {
        ModelSpec spec = Local();
        (long, long) pending = MemoryReservation.PendingHost();
        int probes = 0;
        _engine.HostMemoryProbe = () => ++probes == 1 ? Room : Room with { AvailableCommitBytes = 0 };
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, Work));
        Runner runner = Assert.Single(_loaded);
        Assert.Equal(0, runner.Calls);
        Assert.Equal(1, runner.Releases);
        Assert.Equal(0, _engine.VisionInternal.CachedModelCount);
        Assert.Equal(pending, MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task FailedColdPackingAndFailedWarmForwardReleaseTheRunnerAndReservation()
    {
        ModelSpec spec = Local();
        (long, long) pending = MemoryReservation.PendingHost();
        int probes = 0;
        _engine.HostMemoryProbe = () => ++probes <= 2 ? Room : Full; // Fail at output packing.
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => _engine.Vision.RunAsync(spec, Work));
        Assert.Equal(1, Assert.Single(_loaded).Releases);
        Assert.Equal(0, _engine.VisionInternal.CachedModelCount);
        _engine.HostMemoryProbe = () => Room;
        await _engine.Vision.RunAsync(spec, Work);
        Runner warm = _loaded[1];
        warm.Fail = true;
        await Assert.ThrowsAsync<InvalidOperationException>(() => _engine.Vision.RunAsync(spec, Work));
        Assert.Equal(1, warm.Releases);
        Assert.Throws<ObjectDisposedException>(() => warm.Input!.AsReadOnlySpan<float>().ToArray());
        Assert.Equal(0, _engine.VisionInternal.CachedModelCount);
        Assert.Equal(pending, MemoryReservation.PendingHost());

        await _engine.Vision.RunAsync(spec, Work);
        await _engine.Vision.RunAsync(spec, Work with { Threshold = 0.5 });
        Assert.Equal(1, _loaded[2].Releases);
        Assert.Equal(0.5f, _loaded[3].Threshold);
    }

    private sealed class Runner(float threshold) : ITextGroundedSegmenter
    {
        internal float Threshold => threshold;
        internal Tensor? Input;
        internal int Calls, Releases;
        internal bool Empty, Fail;
        internal Action? DuringForward { get; init; }

        public IReadOnlyList<TextGroundedPromptResult> Segment(IBackend backend, Tensor image, IReadOnlyList<string> prompts)
        {
            Assert.True(backend.Device.IsCpu);
            Assert.Equal(new TensorShape(1, 3, 1, 2), image.Shape);
            Assert.Equal(new float[] { 1, 0, 0, 0, 0, 1 }, image.AsReadOnlySpan<float>().ToArray());
            Assert.Equal("red square", Assert.Single(prompts));
            Input = image;
            Calls++;
            DuringForward?.Invoke();
            if (Fail) throw new InvalidOperationException("Injected SAM 3 failure.");
            return [new TextGroundedPromptResult(prompts[0], 2, 1, Empty ? [] : [new TextGroundedInstance(0.9f, -0.1f, 0, 1, 1, [1, 0])])];
        }

        public void Dispose() => Releases++;
    }

    public void Dispose()
    {
        _engine.Dispose();
        Directory.Delete(_directory, recursive: true);
    }
}
