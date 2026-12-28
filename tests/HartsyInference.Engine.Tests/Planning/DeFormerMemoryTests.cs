using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Exercise the release-specific projection and runtime claims without loading an audio model.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class DeFormerMemoryTests
{
    private static StemSeparatorInfo Small => ModelCatalog.StemSeparators.Single(item => item.Id == "deformer_s");

    private static IEnumerable<(string, TensorShape, DType, bool)> Shapes(int width, int count, bool reorderLast = false)
    {
        yield return ("bottleneck.embed", new TensorShape(1, 1, 12, width), DType.F32, false);
        for (int i = 1; i < count; i++)
            yield return ($"weight.{i}", new TensorShape(3), DType.F32, reorderLast && i == count - 1);
    }

    [Theory]
    [InlineData("deformer_s", 512, 385, 184081160, 184163829, 1347670272, 1314885888)]
    [InlineData("deformer_m", 768, 517, 609997256, 610106807, 1959526656, 1828823040)]
    public void BorrowedExportAndOwnedTorchTensorsShareTheCpuForwardFloor(string variant, int width, int count,
        long exportLength, long torchLength, long minimum, long gpu)
    {
        AudioLoadProfile mapped = DeFormerWeightInventory.Measure(variant, exportLength, Shapes(width, count));
        AudioLoadProfile owned = DeFormerWeightInventory.Measure(variant, torchLength, Shapes(width, count, reorderLast: true));
        Assert.Equal(exportLength, mapped.MappedBytes);
        Assert.Equal(0, mapped.ColdPrivateBytes);
        Assert.Equal(0, owned.MappedBytes);
        Assert.Equal((12L * width + (count - 1) * 3) * 4, owned.MaterializedBytes);
        Assert.Equal(12, owned.LoadScratchBytes);
        Assert.Equal(0, mapped.DevicePeakBytes);
        Assert.Equal(0, owned.DevicePeakBytes);

        // CPU peaks in attention. GPU uses the larger host footprint of projection and upsampling.
        long first = 174L * 616 * 256, second = 174L * 186 * width;
        long decoded = 10 * 2 * 176400 + 2 * 174 * 64;
        long common = first + 13 * second;
        Assert.Equal(minimum, 4 * (common + decoded + 2 * second + 14 * 8004L * width));
        Assert.Equal(gpu, 4 * (common + Math.Max(decoded + 3 * first, second + 8192L * 13 * width)));
        Assert.Equal(gpu, DeFormerWeightInventory.WorkspaceBytes(variant, 0, cpu: false));
        Assert.Equal(minimum, DeFormerWeightInventory.WorkspaceBytes(variant, 0));
        Assert.Equal(minimum + 100, DeFormerWeightInventory.WorkspaceBytes(variant, 1));
        long work = DeFormerWeightInventory.WorkspaceBytes(variant, 176401);
        Assert.Equal(minimum + 100 * 176401, work);
        mapped = mapped with { ForwardWorkspaceBytes = work };
        owned = owned with { ForwardWorkspaceBytes = work };
        Assert.Equal(work, mapped.RequiredHostBytes(cached: false));
        Assert.Equal(work + owned.MaterializedBytes, owned.RequiredHostBytes(cached: false));
        Assert.Equal(work, owned.RequiredHostBytes(cached: true));
    }

    [Fact]
    public void EncodingLongClipsPricesASeparatePhaseAfterTheSegmentWorkIsReleased()
    {
        const int Samples = 50_000_000;
        long wavs = 12 * (44L + 4L * Samples) + 16384 * 2 * 6;
        Assert.Equal(wavs, DeFormerWeightInventory.EncodingBytes(Samples));
        Assert.Equal(96L * Samples + wavs, DeFormerWeightInventory.WorkspaceBytes("deformer_s", Samples, encode: true));
        Assert.Equal(1347670272L + 100L * Samples, DeFormerWeightInventory.WorkspaceBytes("deformer_s", Samples));
    }

    [Fact]
    public async Task RequiredPrefetchIsUnsupportedInPreviewAndExecutionBeforeOpeningAFile()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { Prefetch = "on" } });
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString(), "deformer_s.pt");
        ModelSpec spec = new() { Requested = "deformer", Variant = Small.Id, Modality = Modality.Fx, LocalPath = missing };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Contains("prefetch", fit.Reason);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => engine.Fx.SeparateLocal(Small, missing, [0], [0]));
        Assert.Equal(fit.Reason, error.Message);
        Assert.Empty(engine.AudioRuntime.DeFormer.ResidentKeys);
    }

    [Fact]
    public void ColdInventoryRefusesAChangedCheckpointBeforeReadingTheReplacement()
    {
        using InferenceEngine engine = new("cpu");
        string path = Path.GetTempFileName();
        try
        {
            AudioJob job = engine.FxInternal.DeFormerJob(Small, path, null, cpu: true, samples: 0, verify: null);
            File.WriteAllBytes(path, [1]);
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => engine.AudioRuntime.PreviewWeights(job));
            Assert.Contains("changed", error.Message);
            Assert.DoesNotContain(path, error.Message);
            Assert.Empty(engine.AudioRuntime.DeFormer.ResidentKeys);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void UnrecognizedReleaseOrIncompatibleInventoryHasNoForecast()
    {
        Assert.Throws<InvalidDataException>(() => DeFormerWeightInventory.Measure("deformer_s", 609997256, Shapes(512, 385)));
        Assert.Throws<InvalidDataException>(() => DeFormerWeightInventory.Measure("deformer_s", 184081160, Shapes(768, 385)));
        Assert.Throws<InvalidDataException>(() => DeFormerWeightInventory.Measure("deformer_m", 610106807, Shapes(768, 516)));
        Assert.Throws<InvalidDataException>(() => DeFormerWeightInventory.Measure("deformer_s", 184081160,
            Shapes(512, 384).Append(("bad", new TensorShape(1), DType.F16, false))));
    }

    [Theory]
    [InlineData(184081160)]
    [InlineData(184163829)]
    public async Task BadHeaderFailsDuringPreviewWithoutOpeningARunnerOrLeakingThePath(long releaseBytes)
    {
        using InferenceEngine engine = new("cpu");
        string path = Path.GetTempFileName();
        try
        {
            // A valid release length with an invalid header. No tensor bytes are read.
            using (FileStream file = File.OpenWrite(path)) file.SetLength(releaseBytes);
            AudioJob job = engine.FxInternal.DeFormerJob(Small, path, null, cpu: true, samples: 0, verify: null);
            InvalidDataException failure = Assert.Throws<InvalidDataException>(() => engine.AudioRuntime.PreviewWeights(job));
            Assert.DoesNotContain(path, failure.Message);
            ModelSpec spec = new() { Requested = "deformer:deformer_s", Modality = Modality.Fx, LocalPath = path };
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
            Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
            Assert.Contains("Cannot read the local DeFormer inventory", fit.Reason);
            Assert.DoesNotContain(path, fit.Reason);
            Assert.Null(fit.Estimate);
            Assert.False(job.Cache.IsResident(job.Key));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task CpuPreviewReadsOnlyTheExportHeaderAndDoesNotChargeTheMapAgainstCommit()
    {
        using InferenceEngine engine = new("cpu");
        const int FileBytes = 184081160, DataStart = 65536;
        const long Workspace = 1347670272;
        string path = Path.GetTempFileName();
        try
        {
            // Deliberately unsigned and with no payload written. The loader still verifies the entire
            // release on execution, as checked separately in DeFormerWiringTests.
            Dictionary<string, object> header = [];
            long offset = 0;
            foreach ((string name, TensorShape shape, _, _) in Shapes(512, 385))
            {
                long[] dims = name == "weight.384" ? [(FileBytes - DataStart - offset) / 4]
                    : Enumerable.Range(0, shape.Rank).Select(i => shape[i]).ToArray();
                long end = offset + new TensorShape(dims).ElementCount * 4;
                header.Add(name, new { dtype = "F32", shape = dims, data_offsets = new[] { offset, end } });
                offset = end;
            }
            using (FileStream file = File.OpenWrite(path))
            {
                file.Write(BitConverter.GetBytes((long)DataStart - 8));
                file.Write(JsonSerializer.SerializeToUtf8Bytes(header));
                while (file.Position < DataStart) file.WriteByte(32);
                file.SetLength(FileBytes);
            }

            ModelSpec spec = new() { Requested = "deformer", Variant = "deformer_s", Modality = Modality.Fx, LocalPath = path };
            engine.HostMemoryProbe = static () => new HostMemoryReading(4L << 30, Workspace, Workspace);
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
            Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
            Assert.Equal(FileBytes, fit.Audio!.ColdMappedBytes);
            Assert.Equal(0, fit.Audio.MaterializedBytes);
            Assert.Equal(Workspace, fit.Audio.ForwardWorkspaceBytes);
            Assert.Equal(Workspace, fit.Audio.RequiredHostBytes);
            engine.HostMemoryProbe = static () => new HostMemoryReading(4L << 30, Workspace, Workspace - 1);
            MemoryFit refused = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
            Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
            Assert.Contains("commit", refused.Reason);
            Assert.Empty(engine.AudioRuntime.DeFormer.ResidentKeys);

            using InferenceEngine gpu = new(DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>(), "cuda:61027");
            gpu.HostMemoryProbe = static () => new HostMemoryReading(4L << 30, Workspace, Workspace);
            MemoryFit partial = await gpu.MemoryEstimation.AssessAsync(spec, new(1, 1));
            Assert.Equal(MemoryFitVerdict.Unknown, partial.Verdict);
            Assert.True(partial.Audio!.DevicePeakUnknown);
            Assert.Equal("cuda:61027", partial.Audio.Device);
            Assert.Equal(1314885888, partial.Audio.RequiredHostBytes);
            Assert.Null(partial.Estimate);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    public async Task OneByteDeficitBlocksColdOrWarmWithoutLosingAnExistingRunner(bool mapped, bool cpu)
    {
        using InferenceEngine engine = new("cpu");
        using IBackend? gpu = cpu ? null : DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        IBackend device = gpu ?? engine.Backend;
        AudioRuntime runtime = engine.AudioRuntime;
        AudioLoadProfile profile = DeFormerWeightInventory.Measure("deformer_s", mapped ? 184081160 : 184163829, Shapes(512, 385));
        long workspace = cpu ? 1347670272 : 1314885888;
        long cold = workspace + profile.MaterializedBytes;
        long commit = cold - 1;
        engine.HostMemoryProbe = () => new HostMemoryReading(2 * cold, cold, commit);
        string path = Path.GetTempFileName();
        try
        {
            int loads = 0, samples = 0;
            // Keep the production host projection and cache key. A disposable test runner replaces the signed model.
            AudioJob Job() => engine.FxInternal.DeFormerJob(Small, path, null, cpu, samples: samples, verify: null) with
            {
                Cache = runtime.Tts,
                ReadProfile = () => loads == 0 ? profile : throw new InvalidOperationException("Re-read warm weights."),
            };
            async Task Run()
            {
                AudioJob job = Job();
                await runtime.RunWithLoadAsync(device, job, async (ct, loaded) =>
                {
                    ITtsRunner runner = await runtime.Tts.GetOrLoadAsync(job.Key, _ =>
                    {
                        loads++;
                        Assert.Equal((cold, cold), MemoryReservation.PendingHost());
                        TtsRunner fake = new(24000, (_, _) => [0.25f], new MemoryStream());
                        return Task.FromResult<ITtsRunner>(job.HostWindow!.BeforePublish(fake));
                    }, ct);
                    loaded();
                    Assert.Equal((workspace, workspace), MemoryReservation.PendingHost());
                    return runner;
                }, CancellationToken.None);
            }

            Assert.False(runtime.PreviewWeights(Job(), out AudioLoadProfile? planned)!.Value.Cached);
            Assert.Equal(cold, planned!.RequiredHostBytes(false));
            OutOfHostMemoryException refused = await Assert.ThrowsAsync<OutOfHostMemoryException>(Run);
            Assert.Equal(cold, refused.RequiredBytes);
            Assert.Equal(commit, refused.AvailableBytes);
            Assert.Equal(0, loads);
            commit = cold;
            await Run();
            Assert.True(runtime.PreviewWeights(Job(), out planned)!.Value.Cached);
            Assert.Equal(workspace, planned!.RequiredHostBytes(true));
            samples = 3000;
            workspace += 100L * samples;
            cold = workspace + profile.MaterializedBytes;
            commit = workspace - 1;
            refused = await Assert.ThrowsAsync<OutOfHostMemoryException>(Run);
            Assert.Equal(workspace, refused.RequiredBytes);
            Assert.True(runtime.Tts.IsResident(Job().Key));
            commit = workspace;
            await Run();
            Assert.Equal(1, loads);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task HostOnlyInventoryUsesObservedDevicePressureForAutoButNeverForHardCaps()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioAdmissionTests.AudioDevice gpu = (AudioAdmissionTests.AudioDevice)device;
        AudioRuntime runtime = new()
        {
            HostRoomProbe = static () => 64L << 30,
            AdmissionProbe = static () => new HostMemoryReading(64L << 30, 64L << 30, 64L << 30),
        };
        AudioRunnerCache<MemoryStream> cache = new("fx:deformer");
        AudioLoadProfile profile = DeFormerWeightInventory.Measure("deformer_s", 184081160, Shapes(512, 385));
        AudioJob job = new(cache, "deformer_s") { ReadProfile = () => profile };
        AudioJob capped = job with { Memory = new MemoryPolicy { VramLimit = "90" } };
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(15));
        Task<MemoryStream> Load(AudioJob request, long expectedAvailable) => runtime.RunAsync(device, request,
            ct => cache.GetOrLoadAsync(request.Key, _ =>
            {
                Assert.Equal(expectedAvailable, MemoryReservation.Available(device.DeviceKey, 100));
                gpu.Free = 40;
                return Task.FromResult(new MemoryStream());
            }, ct), timeout.Token);

        using MemoryStream first = await Load(job, 100);
        Assert.True(cache.Unload(job.Key));
        gpu.Free = 100;
        NotSupportedException refused = await Assert.ThrowsAsync<NotSupportedException>(() => Load(capped, 100));
        Assert.Contains("weight forecast", refused.Message);
        using MemoryStream second = await Load(job, 40);
        Assert.Equal(0, runtime.PreviewWeights(job)!.Value.ForecastBytes);
        await Assert.ThrowsAsync<NotSupportedException>(() => Load(capped, 100));
        Assert.True(cache.Unload(job.Key));
        Assert.Equal(100L, MemoryReservation.Available(device.DeviceKey, 100));
    }

    [Fact]
    public async Task PressureAfterLoadingDisposesTheRejectedRunnerBeforePublication()
    {
        using InferenceEngine engine = new("cpu");
        AudioRuntime runtime = engine.AudioRuntime;
        AudioLoadProfile profile = DeFormerWeightInventory.Measure("deformer_s", 184163829, Shapes(512, 385));
        long work = DeFormerWeightInventory.WorkspaceBytes("deformer_s", 3200);
        long free = work + profile.ColdPrivateBytes;
        engine.HostMemoryProbe = () => new HostMemoryReading(4L << 30, free, 4L << 30);
        using MemoryStream storage = new();
        string path = Path.GetTempFileName();
        try
        {
            AudioJob job = engine.FxInternal.DeFormerJob(Small, path, null, cpu: true, samples: 3200, verify: null) with
            {
                Cache = runtime.Tts,
                ReadProfile = () => profile,
            };
            OutOfHostMemoryException refused = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
                runtime.RunWithLoadAsync(engine.Backend, job, (ct, _) => runtime.Tts.GetOrLoadAsync(job.Key, token =>
                {
                    free = work - 1;
                    TtsRunner fake = new(24000, (_, _) => [0.25f], storage);
                    return Task.FromResult<ITtsRunner>(job.HostWindow!.BeforePublish(fake));
                }, ct), CancellationToken.None));
            Assert.Equal(work, refused.RequiredBytes);
            Assert.False(storage.CanRead);
            Assert.False(job.Cache.IsResident(job.Key));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
