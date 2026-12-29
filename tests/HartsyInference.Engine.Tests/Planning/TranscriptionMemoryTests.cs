using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Batch transcription admission with synthetic weights, an in-memory waveform and no device or network dependency.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class TranscriptionMemoryTests
{
    private static readonly AudioLoadProfile Profile = new(MappedBytes: 400, MaterializedBytes: 30, DeviceWeightBytes: 60, DecodeCacheBytes: 10);

    [Theory]
    [InlineData("whisper", "tiny", "openai/whisper-tiny")]
    [InlineData("distilwhisper", "large-v3.5", "distil-whisper/distil-large-v3.5")]
    public void RawAndSeparatedSelectorsResolveTheSameRunnerAndProfile(string family, string variant, string repo)
    {
        ModelSpec resolved = ModelResolver.Resolve($"{family}:{variant}", null, Modality.Transcribe);
        ModelSpec separated = ModelResolver.Resolve(family, null, Modality.Transcribe) with { Variant = variant };
        Assert.Equal(repo, TranscribeService.ResolveTarget(resolved).Repo);
        Assert.Equal(repo, TranscribeService.ResolveTarget(separated).Repo);
        using InferenceEngine engine = new("cpu");
        Assert.NotNull(engine.TranscribeInternal.BatchJob(resolved, repo).ReadProfile);
        Assert.NotNull(engine.TranscribeInternal.BatchJob(separated, repo).ReadProfile);
    }

    [Fact]
    public async Task PreviewValidatesTheDeviceBeforeOpeningItAndExcludesTheUnprofiledSpeakerEncoder()
    {
        using InferenceEngine denied = new("cuda:61331");
        ModelSpec spec = ModelResolver.Resolve("whisper:tiny", null, Modality.Transcribe);
        MemoryEstimateRequest blocked = new(1, 1) { Memory = new() { Devices = ["cuda:61332"] } };
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => denied.MemoryEstimation.AssessAsync(spec, blocked));
        Assert.Contains("allowed", error.Message);

        using InferenceEngine cpu = new("cpu");
        MemoryFit missing = await cpu.MemoryEstimation.AssessAsync(spec, new(1, 1) { Diarization = true });
        Assert.Equal(MemoryFitVerdict.Unknown, missing.Verdict);
        Assert.Contains("CAM++", missing.Reason);
        Assert.Null(missing.Audio);
    }

    [Fact]
    public async Task MissingLocalInventoryDoesNotFallBackToDirectorySizingOrClaimAFit()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "whisper:unlisted/whisper-test", Modality = Modality.Transcribe };
        string repo = TranscribeService.ResolveTarget(spec).Repo;
        AudioJob job = engine.TranscribeInternal.BatchJob(spec, repo) with
        {
            EstimateWeightBytes = static () => throw new InvalidOperationException("Preview must not synchronize the model cache."),
        };
        Assert.Equal(0L, engine.AudioRuntime.PreviewWeights(job, out AudioLoadProfile? profile)!.Value.ForecastBytes);
        Assert.Null(profile);
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Null(fit.Audio);
        Assert.False(engine.AudioRuntime.HasResidentRunners);
    }

    [Theory]
    [InlineData(false, 40L)]
    [InlineData(true, 10L)]
    public void OnlyColdConversionsAndPerWindowDecodeStateNeedAnonymousRoom(bool cached, long expected)
    {
        List<MemoryClaim> claims = [];
        Profile.AddHostClaims(claims, cached, room: 40, commit: 0);
        Assert.Collection(claims,
            host => Assert.Equal(new MemoryClaim("host", expected, 40), host),
            commit => Assert.Equal(new MemoryClaim("commit", expected, 0), commit));
        Assert.Throws<OutOfHostMemoryException>(() => MemoryReservation.Acquire(claims));
        Assert.Equal(40L, MemoryReservation.Available("host", 40));
        claims.Clear();
        Profile.AddHostClaims(claims, cached, room: null, commit: null);
        Assert.Equal(new MemoryClaim("host", expected, null), Assert.Single(claims));
    }

    [Fact]
    public async Task LeaseFirstLoadReservesOnlyWeightsAndRetainsDecodeCostsForSubsequentBatches()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = ModelResolver.Resolve("whisper:tiny", null, Modality.Transcribe);
        string repo = TranscribeService.ResolveTarget(spec).Repo;
        long room = 29;
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, room, room);
        AudioRuntime runtime = engine.AudioRuntime;
        runtime.HostRoomProbe = () => room;
        AudioJob job = engine.TranscribeInternal.BatchJob(spec, repo) with { ReadProfile = static () => Profile };
        int loads = 0, calls = 0;
        void DuringDecode(AudioRequest input)
        {
            Action<long> pending = Assert.IsType<Action<long>>(input.PendingDecodeBytes);
            Assert.Equal((10L, 10L), MemoryReservation.PendingHost());
            for (int window = 0; window < 2; window++)
            {
                pending(10);
                Assert.Equal((10L, 10L), MemoryReservation.PendingHost());
                pending(4);
                Assert.Equal((4L, 4L), MemoryReservation.PendingHost());
                pending(0);
                Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
                using MemoryReservation other = MemoryReservation.AcquireHost(new HostMemoryReading(1000, 10, 10),
                    10, CancellationToken.None);
                Assert.Throws<OutOfHostMemoryException>(() => pending(10));
            }
            calls++;
        }
        Task<ITranscriberLease> Open() => engine.TranscribeInternal.OpenRunnerAsync(job, SttCatalog.Whisper, _ =>
        {
            loads++;
            Assert.Equal((30L, 30L), MemoryReservation.PendingHost());
            SttRunner runner = new((_, _, input) =>
            {
                DuringDecode(input);
                return "ok";
            })
            {
                Timed = (_, _, input) =>
                {
                    DuringDecode(input);
                    return [new SttSegment { Text = "ok", IsWord = true, Start = 0, End = 0.1 }];
                },
            };
            return Task.FromResult<ISttRunner>(runner);
        }, CancellationToken.None);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(Open);
        Assert.Equal(0, loads);
        room = 30;
        AudioRequest request = new() { Audio = new AudioClip { Data = AudioClipCodec.EncodeWav(new float[1600], null, 16_000) } };
        float[] pcm = new float[1600];
        using (ITranscriberLease lease = await Open())
        {
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            room = 9;
            Assert.Throws<OutOfHostMemoryException>(() => lease.Transcribe(pcm, 16_000, request));
            Assert.Throws<OutOfHostMemoryException>(() => lease.TranscribeWords(pcm, 16_000, request));
            Assert.Equal(0, calls);
            room = 10;
            Assert.Equal("ok", lease.Transcribe(pcm, 16_000, request));
            Assert.Equal("ok", Assert.Single(lease.TranscribeWords(pcm, 16_000, request)).Word);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        Assert.True(runtime.PreviewWeights(job, out AudioLoadProfile? resident)!.Value.Cached);
        Assert.Equal(Profile, resident);
        room = 9;
        MemoryFit blocked = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
        Assert.Equal(10, blocked.Audio!.RequiredHostBytes);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Transcribe.RunAsync(spec, request));
        room = 10;
        await engine.Transcribe.RunAsync(spec, request);
        Assert.Equal(1, loads);
        Assert.Equal(3, calls);
        Assert.Null(request.PendingDecodeBytes);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task LeaseWithoutAnInitialInventoryStillChecksActualCpuDecodeBytes()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = ModelResolver.Resolve("whisper:tiny", null, Modality.Transcribe);
        string repo = TranscribeService.ResolveTarget(spec).Repo;
        long room = 9;
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, room, room);
        AudioJob job = engine.TranscribeInternal.BatchJob(spec, repo) with
        {
            ReadProfile = static () => null,
            EstimateWeightBytes = static () => 0,
        };

        static void StartDecode(AudioRequest input)
        {
            input.PendingDecodeBytes?.Invoke(10);
            Assert.Equal((10L, 10L), MemoryReservation.PendingHost());
            input.PendingDecodeBytes?.Invoke(0);
        }

        SttRunner runner = new((_, _, input) =>
        {
            StartDecode(input);
            return "ok";
        })
        {
            Timed = (_, _, input) =>
            {
                StartDecode(input);
                return [new SttSegment { Text = "ok", IsWord = true, Start = 0, End = 0.1 }];
            },
        };
        using ITranscriberLease lease = await engine.TranscribeInternal.OpenRunnerAsync(job, SttCatalog.Whisper,
            _ => Task.FromResult<ISttRunner>(runner), CancellationToken.None);
        AudioRequest request = new() { Audio = new AudioClip { Data = [] } };
        float[] pcm = new float[1600];
        Assert.Throws<OutOfHostMemoryException>(() => lease.Transcribe(pcm, 16_000, request));
        Assert.Throws<OutOfHostMemoryException>(() => lease.TranscribeWords(pcm, 16_000, request));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        room = 10;
        Assert.Equal("ok", lease.Transcribe(pcm, 16_000, request));
        Assert.Equal("ok", Assert.Single(lease.TranscribeWords(pcm, 16_000, request)).Word);
        Assert.Null(request.PendingDecodeBytes);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task WarmServicePreviewAndTranscriptionAgreeOnTheRemainingDecodeBytes()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(15));
        ModelSpec spec = ModelResolver.Resolve("whisper:tiny", null, Modality.Transcribe);
        string repo = TranscribeService.ResolveTarget(spec).Repo;
        AudioRuntime runtime = engine.AudioRuntime;
        long room = 39;
        runtime.HostRoomProbe = () => room;
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, room, 1000);
        AudioJob job = engine.TranscribeInternal.BatchJob(spec, repo) with { ReadProfile = static () => Profile };
        int loads = 0;
        int decodes = 0;
        Task<ISttRunner> Load() => runtime.RunWithLoadAsync(engine.Backend, job, async (ct, weightsLoaded) =>
        {
            Assert.Null(runtime.PreviewWeights(job));
            Assert.Equal(0L, MemoryReservation.Available("host", room));
            ISttRunner runner = await runtime.Stt.GetOrLoadAsync(repo, _ =>
            {
                loads++;
                return Task.FromResult<ISttRunner>(new SttRunner((_, audio, _) =>
                {
                    decodes++;
                    Assert.Equal(1600, audio.Length);
                    Assert.Equal(0L, MemoryReservation.Available("host", room));
                    return "test";
                }) { MaxInputSeconds = 30 });
            }, ct);
            weightsLoaded();
            weightsLoaded();
            // Another engine sees the conversion in physical readings. Only the window is pending.
            Assert.Equal(30L, MemoryReservation.Available("host", room));
            if (OperatingSystem.IsWindows() && Core.Memory.Host.HostMemoryInfo.AvailableCommitBytes().HasValue)
                Assert.Equal(30L, MemoryReservation.Available("commit", room));
            using MemoryReservation other = MemoryReservation.Acquire([new("host", 30, room)], ct);
            Assert.Equal(0L, MemoryReservation.Available("host", room));
            return runner;
        }, timeout.Token);

        Assert.False(runtime.PreviewWeights(job, out AudioLoadProfile? cold)!.Value.Cached);
        Assert.Equal(Profile, cold);
        OutOfHostMemoryException failed = await Assert.ThrowsAsync<OutOfHostMemoryException>(Load);
        Assert.Equal(40L, failed.RequiredBytes);
        Assert.Equal(0, loads);
        Assert.Equal(room, MemoryReservation.Available("host", room));
        room = 40;
        await Load();
        Assert.Equal(1, loads);
        Assert.Equal(room, MemoryReservation.Available("host", room));

        AudioRequest request = new() { Audio = new AudioClip { Data = AudioClipCodec.EncodeWav(new float[1600], null, 16_000) } };
        MemoryEstimateRequest work = new(1, 1);
        room = 9;
        MemoryFit refused = await engine.MemoryEstimation.AssessAsync(spec, work, timeout.Token);
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        failed = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Transcribe.RunAsync(spec, request, timeout.Token));
        Assert.Equal(refused.Audio!.RequiredHostBytes, failed.RequiredBytes);
        Assert.Equal(0, decodes);
        Assert.Equal(room, MemoryReservation.Available("host", room));

        room = 10;
        MemoryFit accepted = await engine.MemoryEstimation.AssessAsync(spec, work, timeout.Token);
        Assert.Equal(MemoryFitVerdict.Unknown, accepted.Verdict);
        AudioMemoryPlan plan = Assert.IsType<AudioMemoryPlan>(accepted.Audio);
        Assert.True(plan.Cached);
        Assert.Equal(Profile.MappedBytes, plan.ColdMappedBytes);
        Assert.Equal(Profile.MaterializedBytes, plan.MaterializedBytes);
        Assert.Equal(Profile.DecodeCacheBytes, plan.DecodeCacheBytes);
        Assert.Equal(room, plan.RequiredHostBytes);
        Assert.Equal(Profile.DeviceWeightBytes, plan.DeviceWeightBytes);
        Assert.Null(plan.HeldDeviceBytes);
        Assert.Equal(0L, plan.RequiredDeviceBytes);
        Assert.Null((await engine.MemoryEstimation.AssessAsync(spec, work with { Batch = 2 }, timeout.Token)).Audio);
        Assert.Equal("test", (await engine.Transcribe.RunAsync(spec, request, timeout.Token)).Text);
        Assert.Equal(1, decodes);
        Assert.Equal(room, MemoryReservation.Available("host", room));
        Assert.True(runtime.Stt.Unload(repo));
        Assert.False(runtime.PreviewWeights(job, out AudioLoadProfile? afterUnload)!.Value.Cached);
        Assert.Equal(Profile, afterUnload);
    }

    [Fact]
    public async Task CudaWhisperBatchAndLeaseChargeDecoderOnlyOnDevice()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioAdmissionTests.AudioDevice gpu = (AudioAdmissionTests.AudioDevice)device;
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "70" }) { HostRoomProbe = static () => 30 };
        AudioJob job = new(runtime.Stt, "whisper-test") { ReadProfile = static () => Profile };
        Assert.Equal(30L, Profile.TranscriptionHost(cuda: true).RequiredHostBytes(cached: false));
        Assert.Equal(0L, Profile.TranscriptionHost(cuda: true).RequiredHostBytes(cached: true));
        Assert.Equal(40L, Profile.TranscriptionHost(cuda: false).RequiredHostBytes(cached: false));

        void Decode(AudioRequest input)
        {
            Action<long> pending = Assert.IsType<Action<long>>(input.PendingDecodeBytes);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, 10));
            for (int pass = 0; pass < 2; pass++)
            {
                pending(10);
                Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, 10));
                pending(0);
                Assert.Equal(10L, MemoryReservation.Available(device.DeviceKey, 10));
                using MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim(device.DeviceKey, 1, 10)]);
                Assert.Throws<OutOfVramException>(() => pending(10));
            }
        }
        SttRunner runner = new((_, _, input) =>
        {
            Decode(input);
            return "ok";
        })
        {
            Timed = (_, _, input) =>
            {
                Decode(input);
                return [new SttSegment { Text = "ok", IsWord = true, Start = 0, End = 0.1 }];
            },
        };
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(15));
        await runtime.RunAsync(device, job, ct =>
        {
            Assert.Equal(0L, MemoryReservation.Available("host", 30));
            Assert.Equal(30L, MemoryReservation.Available(device.DeviceKey, 100));
            return runtime.Stt.GetOrLoadAsync(job.Key, _ => Task.FromResult<ISttRunner>(runner), ct);
        }, timeout.Token);
        using (TranscriberLease lease = new(runtime, job.Key, runner, device, SttCatalog.Whisper,
            static () => throw new InvalidOperationException("CUDA cache must not probe host RAM."), Profile.DecodeCacheBytes))
        {
            AudioRequest request = new() { Audio = new AudioClip { Data = [] } };
            gpu.Free = 9;
            Assert.Throws<OutOfVramException>(() => lease.Transcribe(new float[1600], 16_000, request));
            gpu.Free = 10;
            Assert.Equal("ok", lease.Transcribe(new float[1600], 16_000, request));
            Assert.Equal("ok", Assert.Single(lease.TranscribeWords(new float[1600], 16_000, request)).Word);
            Assert.Null(request.PendingDecodeBytes);
            Assert.Equal(10L, MemoryReservation.Available(device.DeviceKey, 10));
        }
        Assert.True(runtime.Stt.Unload(job.Key));
    }

    [Fact]
    public async Task CudaBatchBorrowsColdClaimAndKeepsOnlyReserveBetweenPasses()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioAdmissionTests.AudioDevice gpu = (AudioAdmissionTests.AudioDevice)device;
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "70", VramReserve = "5" }) { HostRoomProbe = static () => 30 };
        using CancellationTokenSource stop = new(TimeSpan.FromSeconds(15));
        WhisperDeviceWindow window = new(device, stop.Token);
        AudioJob job = new(runtime.Stt, "whisper-test")
        {
            ReadProfile = static () => Profile,
            DecodeWindow = window,
        };
        gpu.Free = 75;
        await runtime.RunWithLoadAsync(device, job, (_, loaded) =>
        {
            loaded();
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            gpu.Free = 14;
            Assert.Throws<OutOfVramException>(() => window.Claim(10));
            gpu.Free = 15;
            window.Claim(10);
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, 75));
            gpu.Free = 5;
            window.Claim(0);
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, 5));
            Assert.Equal(10L, MemoryReservation.Available(device.DeviceKey, 15));

            gpu.Total = 0;
            Assert.Throws<NotSupportedException>(() => window.Claim(10));
            gpu.Total = 100;
            gpu.Free = 14;
            Assert.Throws<OutOfVramException>(() => window.Claim(10));
            gpu.OnTrim = () => { gpu.Free = 15; return null; };
            window.Claim(10);
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, 15));
            window.Claim(0);
            Assert.Equal(10L, MemoryReservation.Available(device.DeviceKey, 15));
            return Task.FromResult(0);
        }, stop.Token);
        Assert.Equal(15L, MemoryReservation.Available(device.DeviceKey, 15));
    }

    [Fact]
    public void CudaDecodeRechecksBeforeAllocationAndCleansUpCancelledPass()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioAdmissionTests.AudioDevice gpu = (AudioAdmissionTests.AudioDevice)device;
        using CancellationTokenSource stop = new();
        using (WhisperDeviceWindow window = new(device, stop.Token))
        {
            gpu.Free = 10;
            window.Claim(10);
            gpu.Free = 9;
            gpu.OnTrim = () => { gpu.Total = 0; return null; };
            Assert.Throws<OutOfVramException>(() => window.Claim(10));
            gpu.Total = 100;
            gpu.Free = 10;
            window.Claim(10);
            stop.Cancel();
            Assert.Throws<OperationCanceledException>(() => window.Claim(0));
        }
        Assert.Equal(10L, MemoryReservation.Available(device.DeviceKey, 10));
    }

    [Fact]
    public async Task DeviceMeasurementsCannotCreditAnExpiredDecodeCache()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioAdmissionTests.AudioDevice gpu = (AudioAdmissionTests.AudioDevice)device;
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "70", VramReserve = "5" }) { HostRoomProbe = static () => 1000 };
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "distil-whisper/distil-large-v3") { ReadProfile = static () => Profile };
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(15));
        Assert.Equal(70L, runtime.PreviewWeights(job)!.Value.ForecastBytes);
        using MemoryStream loaded = await runtime.RunAsync(device, job, ct =>
        {
            Assert.Equal(25L, MemoryReservation.Available(device.DeviceKey, 100));
            gpu.Free = 32;
            return cache.GetOrLoadAsync(job.Key, static _ => Task.FromResult(new MemoryStream()), ct);
        }, timeout.Token);
        AudioJob warm = job with { ReadProfile = static () => throw new InvalidOperationException("Runner was already loaded.") };
        (bool cached, long forecast, long? held) = runtime.PreviewWeights(warm, out AudioLoadProfile? profile)!.Value;
        Assert.True(cached);
        Assert.Equal(Profile, profile);
        Assert.Equal(60L, held);
        Assert.Equal((70L, 15L), AudioRuntime.PlanDeviceWeights(forecast, held!.Value, 5));
        gpu.Free = 14;
        await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync(device, warm, static _ => Task.FromResult(1), timeout.Token));
        gpu.Free = 15;
        await runtime.RunAsync(device, warm, _ =>
        {
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, 15));
            return Task.FromResult(1);
        }, timeout.Token);
        Assert.Equal(15L, MemoryReservation.Available(device.DeviceKey, 15));
        Assert.True(cache.Unload(job.Key));
    }
}
