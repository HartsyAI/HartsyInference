using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Duo;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Both native transcription routes share an engine and a runner cache across requests.</summary>
public sealed class TranscribeMemoryPolicyTests
{
    private static ModelSpec Spec(bool score) => new() { Requested = score ? "sheetsage2" : "coheretranscribe", Modality = Modality.Transcribe };

    private static AudioRequest Request(MemoryPolicy? policy = null) => new()
    {
        Audio = new AudioClip { Format = "wav", Data = AudioClipCodec.EncodeWav(new float[1600], null, 16_000) },
        Memory = policy,
    };

    private static Task Run(InferenceEngine engine, ModelSpec spec, AudioRequest request, bool score) =>
        score ? engine.Transcribe.RunScoreAsync(spec, request) : engine.Transcribe.RunAsync(spec, request);

    [Fact]
    public async Task PinnedTranscriberRefusesPerCallPoliciesBeforeDecodingAndRemainsUsable()
    {
        using CpuBackend cpu = new();
        AudioRuntime runtime = new();
        int calls = 0;
        using SttRunner runner = new((_, _, _) =>
        {
            calls++;
            return "ok";
        })
        {
            Timed = (_, _, _) =>
            {
                calls++;
                return [new SttSegment { Text = "ok", IsWord = true, Start = 0, End = 0.1 }];
            },
        };
        using ITranscriberLease lease = await runtime.OpenLeaseAsync(cpu, runtime.Stt, "test",
            _ => Task.FromResult<ISttRunner>(runner), loaded => new TranscriberLease(runtime, "test", loaded, cpu, SttCatalog.Whisper),
            CancellationToken.None);
        float[] pcm = new float[1600];
        AudioRequest capped = Request(new() { RamLimit = "1 MiB" });
        AudioRequest unload = Request(new() { Retention = "unload" });
        ArgumentException plain = Assert.Throws<ArgumentException>(() => lease.Transcribe(pcm, 16_000, capped));
        ArgumentException timed = Assert.Throws<ArgumentException>(() => lease.TranscribeWords(pcm, 16_000, unload));
        Assert.Contains("ITranscribeService.RunAsync", plain.Message);
        Assert.Contains("ITranscribeService.RunAsync", timed.Message);
        Assert.Equal(0, calls);
        Assert.Equal("ok", lease.Transcribe(pcm, 16_000, Request()));
        Assert.Equal("ok", Assert.Single(lease.TranscribeWords(pcm, 16_000, Request())).Word);
        Assert.Equal(2, calls);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task DeniedPrimaryIsRejectedBeforeBackendInitialization(bool score)
    {
        using InferenceEngine engine = new("cuda:61331");
        AudioRequest request = Request(new() { Devices = ["cuda:61332"] });
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => Run(engine, Spec(score), request, score));
        Assert.Contains("allowed", error.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RequestRetentionAndStorageRestrictionsAreLocalToOneCall(bool score)
    {
        DuoTrackingDevice device = new(new CpuBackend(), DeviceKind.Cuda(61036));
        using InferenceEngine engine = new(device.Backend, "cpu");
        ModelSpec spec = Spec(score);
        string key = TranscribeService.ResolveTarget(spec).Repo;
        AudioRunnerCache<ISttRunner> cache = engine.AudioRuntime.Stt;
        List<MemoryPolicy?> observed = [];
        SttRunner runner = new((_, _, input) =>
        {
            observed.Add(input.Memory);
            return "ok";
        })
        {
            Scored = (_, _, input, _, _) =>
            {
                observed.Add(input.Memory);
                return new ScoreTranscriptResult { FullAbc = "score", MelodyAbc = "melody", Duration = 1, WindowCount = 1 };
            },
        };
        await cache.GetOrLoadAsync(key, _ => Task.FromResult<ISttRunner>(runner), CancellationToken.None);

        AudioRequest blocked = Request(new() { StorageOffload = "off" });
        await Assert.ThrowsAsync<NotSupportedException>(() => Run(engine, spec, blocked, score));
        Assert.Empty(observed);
        Assert.True(cache.IsResident(key));

        await Run(engine, spec, Request(new() { Retention = "keep", AllowFallback = false }), score);
        await Run(engine, spec, Request(), score);
        Assert.True(cache.IsResident(key));
        Assert.Equal("keep", observed[0]?.Retention);
        Assert.False(observed[0]?.AllowFallback);
        Assert.Null(observed[1]);
        await Run(engine, spec, Request(new() { Retention = "unload" }), score);
        Assert.Equal("unload", observed[2]?.Retention);
        Assert.False(cache.IsResident(key));
    }

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(false, false, true)]
    [InlineData(true, false, false)]
    [InlineData(true, true, true)]
    public async Task UnpricedDiarizerAndScoreWeightsCannotBypassDeviceBudgets(bool writesScore, bool scoreRoute, bool reserve)
    {
        DuoTrackingDevice device = new(new CpuBackend(), DeviceKind.Cuda(61038));
        using InferenceEngine engine = new(device.Backend, "cpu");
        ModelSpec spec = Spec(writesScore);
        string key = TranscribeService.ResolveTarget(spec).Repo;
        SttRunner sentinel = new((_, _, _) => throw new InvalidOperationException("admission should run first"));
        await engine.AudioRuntime.Stt.GetOrLoadAsync(key, _ => Task.FromResult<ISttRunner>(sentinel), CancellationToken.None);
        AudioRequest request = Request(reserve ? new() { VramReserve = "1 MiB" } : new() { VramLimit = "1 GiB" })
            with { Diarization = !writesScore };
        NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() => Run(engine, spec, request, scoreRoute));
        Assert.Contains(writesScore ? "SheetSage2" : "CAM++", error.Message);
        Assert.True(engine.AudioRuntime.Stt.IsResident(key));
        Assert.Equal(TranscribeService.MissingProfile(true, request.Memory, !writesScore, writesScore), error.Message);
        Assert.Null(TranscribeService.MissingProfile(true, null, !writesScore, writesScore));
        Assert.Null(TranscribeService.MissingProfile(false, request.Memory, !writesScore, writesScore));
    }

    [Fact]
    public async Task ServerRetentionAndFallbackCannotBeOverriddenByOneRequest()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions
        {
            Memory = new() { Retention = "keep", AllowFallback = false, VramLimit = "2 GiB", VramReserve = "256 MiB" },
        });
        ModelSpec spec = Spec(false);
        string key = TranscribeService.ResolveTarget(spec).Repo;
        MemoryPolicy? observed = null;
        SttRunner runner = new((_, _, request) =>
        {
            observed = request.Memory;
            return "ok";
        });
        await engine.AudioRuntime.Stt.GetOrLoadAsync(key, _ => Task.FromResult<ISttRunner>(runner), CancellationToken.None);
        await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Transcribe.RunAsync(spec, Request(new() { Retention = "unload" })));
        AudioRequest broader = Request(new() { VramLimit = "3 GiB", VramReserve = "1 MiB", AllowFallback = true });
        await engine.Transcribe.RunAsync(spec, broader);
        Assert.Equal("keep", observed?.Retention);
        Assert.False(observed?.AllowFallback);
        Assert.Equal(2L << 30, observed?.VramLimitBytes);
        Assert.Equal(256L << 20, observed?.VramReserveBytes);
        Assert.True(broader.Memory!.AllowFallback);
        await engine.Transcribe.RunAsync(spec, Request(new() { VramLimit = "1 GiB" }));
        Assert.Equal(1L << 30, observed?.VramLimitBytes);
        await engine.Transcribe.RunAsync(spec, Request());
        Assert.Equal(2L << 30, observed?.VramLimitBytes);
        Assert.True(engine.AudioRuntime.Stt.IsResident(key));
    }

    [Fact]
    public async Task DeviceAdmissionUsesTheStricterLimitAndReserveForThisCallOnly()
    {
        DuoTrackingDevice device = new(new CpuBackend(), DeviceKind.Cuda(61037)) { Capacity = 100 };
        using IBackend backend = device.Backend;
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "60", VramReserve = "40" });
        AudioJob job = new(runtime.Stt, "sample", static () => 60);
        int calls = 0;
        Task<int> Execute(AudioJob input) => runtime.RunAsync(backend, input,
            _ => Task.FromResult(++calls), CancellationToken.None);

        await Assert.ThrowsAsync<OutOfVramException>(() => Execute(job with { Memory = new() { VramLimit = "59" } }));
        await Assert.ThrowsAsync<OutOfVramException>(() => Execute(job with { Memory = new() { VramReserve = "41" } }));
        await Assert.ThrowsAsync<OutOfVramException>(() => Execute(job with
        {
            EstimateWeightBytes = static () => 61, Memory = new() { VramLimit = "100", VramReserve = "0" },
        }));
        device.Capacity = 99;
        await Assert.ThrowsAsync<OutOfVramException>(() => Execute(job with { Memory = new() { VramReserve = "0" } }));
        device.Capacity = 100;
        Assert.Equal(1, await Execute(job));
        Assert.Null(job.Memory);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task CappedWhisperRequiresTheProfileEvenAfterAnOrdinaryLease(bool cached)
    {
        DuoTrackingDevice device = new(new CpuBackend(), DeviceKind.Cuda(61039));
        using IBackend backend = device.Backend;
        AudioRuntime runtime = new();
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob ordinary = new(cache, "runner", static () => 10);
        using MemoryStream runner = new();
        Task<MemoryStream> Run(AudioJob input) => runtime.RunAsync(backend, input, ct =>
            cache.GetOrLoadAsync(input.Key, _ => Task.FromResult(runner), ct), CancellationToken.None);

        if (cached) Assert.Same(runner, await Run(ordinary));
        AudioJob capped = ordinary with { Memory = new() { VramLimit = "100" } };
        AudioJob whisper = capped with { ReadProfile = static () => null };
        NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() => Run(whisper));
        Assert.Contains("Whisper inventory", error.Message);
        Assert.Equal(cached, cache.IsResident(ordinary.Key));
        // A runner without a dedicated profile still uses its existing weight estimate.
        Assert.Same(runner, await Run(capped));
        Assert.Same(runner, await Run(whisper with { Memory = null }));
    }

    [Fact]
    public async Task FallbackCannotLeakBetweenCallsOrWeakenTheServer()
    {
        using CpuBackend cpu = new();
        AudioRuntime runtime = new();
        AudioJob job = new(runtime.Stt, "retry");
        int attempts = 0;
        Task<int> Execute(AudioRuntime owner, AudioJob input) => owner.RunAsync(cpu, input, _ =>
            ++attempts == 1 ? Task.FromException<int>(new OutOfVramException("test")) : Task.FromResult(attempts), CancellationToken.None);

        await Assert.ThrowsAsync<OutOfVramException>(() => Execute(runtime, job with { Memory = new() { AllowFallback = false } }));
        Assert.Equal(1, attempts);
        attempts = 0;
        Assert.Equal(2, await Execute(runtime, job));
        attempts = 0;
        AudioRuntime restricted = new(new MemoryPolicy { AllowFallback = false });
        await Assert.ThrowsAsync<OutOfVramException>(() =>
            Execute(restricted, new AudioJob(restricted.Stt, "retry") { Memory = new() { AllowFallback = true } }));
        Assert.Equal(1, attempts);
    }
}
