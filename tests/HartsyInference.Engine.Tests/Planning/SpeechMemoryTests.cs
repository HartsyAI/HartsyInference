using HartsyInference.Audio.Streaming;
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

/// <summary>Exercise admission and runner lifetime without any network, hardware or real voices.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class SpeechMemoryTests
{
    private static readonly AudioLoadProfile Voice = new(0, 21, 0, 0) { SourceBufferBytes = 79 };
    private static readonly ModelSpec Spec = new() { Modality = Modality.Speech, Requested = "piper:en_US-joe-medium" };
    private static readonly SpeechRequest Work = new() { Text = "Ready." };
    private const string Key = "rhasspy/piper-voices|en_US-joe-medium";

    [Theory]
    [InlineData(99, 100)]
    [InlineData(100, 99)]
    [InlineData(0, 0)]
    public async Task OneShortResourceRefusesPreviewBufferedStreamAndLeaseBeforeLoading(long ram, long commit)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, ram, commit);
        int probes = 0;
        engine.SpeechInternal.PiperInventory = voice =>
        {
            Assert.Equal("en_US-joe-medium", voice);
            probes++;
            return Voice;
        };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(100, fit.Audio!.RequiredHostBytes);
        Assert.Equal(79, fit.Audio.SourceBufferBytes);
        Assert.Equal(21, fit.Audio.MaterializedBytes);
        Assert.Equal(ram, fit.Audio.AvailableHostBytes);
        Assert.Equal(commit, fit.Audio.AvailableCommitBytes);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Speech.SynthesizeAsync(Spec, Work));
        Assert.Equal(100, error.RequiredBytes);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(async () =>
        {
            await foreach (AudioChunk _ in engine.Speech.SynthesizeStreamAsync(Spec, Work)) Assert.Fail("No audio before admission.");
        });
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Speech.OpenSynthesizerAsync(Spec));
        Assert.Equal(4, probes);
        Assert.True(engine.AudioRuntime.Tts.IsEmpty);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task SelectedVoiceAndCgroupRoomDetermineTheLoadMinimum()
    {
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 0, null) { AnonymousRoomBytes = 100 };
        engine.SpeechInternal.PiperInventory = voice => voice == "en_US-other-medium" ? Voice : null;
        MemoryEstimateRequest request = new(1, 1) { Voice = "en_US-other-medium" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, request);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(100, fit.Audio!.AvailableHostBytes);
        Assert.Null(fit.Audio.AvailableCommitBytes);
        Assert.Equal(100, (await engine.MemoryEstimation.EstimateAsync(Spec, request)).PeakBytes(false, static _ => true));
        Assert.Null((await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1))).Audio);
        Assert.Null((await engine.MemoryEstimation.AssessAsync(Spec with { Requested = "kokoro" }, request)).Audio);
        await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(Spec with { Modality = Modality.Music }, request));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(Spec, request with { Batch = 2 }));
    }

    [Fact]
    public async Task PinnedDefaultVoiceRejectsUnloadAcrossAliasesWithoutDisruptingItsLease()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        const string key = "rhasspy/piper-voices|en_US-lessac-medium";
        ModelSpec spec = Spec with { Requested = "piper" };
        AudioRuntime runtime = engine.AudioRuntime;
        await runtime.Tts.GetOrLoadAsync(key, _ => Task.FromResult<ITtsRunner>(new TtsRunner(22050, (_, _) => [0.25f])), CancellationToken.None);
        using ISynthesizerLease lease = await engine.Speech.OpenSynthesizerAsync(spec);
        Assert.True(runtime.Tts.IsPinned(key));
        SpeechRequest unload = Work with { Voice = "en_US-lessac-medium", Memory = new() { Retention = "unload" } };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec with { Requested = "piper:default" }, new(1, 1) { Memory = unload.Memory });
        Assert.Contains("pinned", fit.Reason);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Speech.SynthesizeAsync(spec, unload));
        Assert.Throws<NotSupportedException>(() => lease.Synthesize("Hi.", unload));
        Assert.Equal(0.25f, Assert.Single(lease.Synthesize("Hi.", Work)));
        Assert.True(runtime.Tts.IsResident(key));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task CachedVoiceSkipsColdBuffersAndRequestUnloadReleasesOnlyAfterSynthesis(bool stream)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = new("cpu");
        long free = 100;
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, free, free);
        AudioRuntime runtime = engine.AudioRuntime;
        AudioJob job = new(runtime.Tts, Key) { ReadProfile = static () => Voice };
        await runtime.RunWithLoadAsync(engine.Backend, job, async (ct, loaded) =>
        {
            Assert.Equal((100L, 100L), MemoryReservation.PendingHost());
            ITtsRunner runner = await runtime.Tts.GetOrLoadAsync(Key, _ =>
                Task.FromResult<ITtsRunner>(new TtsRunner(22050, (_, _) => [0.5f, -0.5f])), ct);
            loaded();
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            return runner;
        }, CancellationToken.None);
        free = 0;
        engine.SpeechInternal.PiperInventory = _ => throw new InvalidOperationException("Warm requests must use the resident profile.");
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.True(fit.Audio!.Cached);
        Assert.Equal(0, fit.Audio.RequiredHostBytes);
        SpeechRequest request = Work with { Memory = new() { Retention = "unload", MultiGpu = "off" } };
        if (stream)
        {
            int received = 0;
            await foreach (AudioChunk chunk in engine.Speech.SynthesizeStreamAsync(Spec, request))
            {
                Assert.True(runtime.Tts.IsResident(Key));
                received++;
            }
            Assert.Equal(1, received);
        }
        else
        {
            AudioResult result = await engine.Speech.SynthesizeAsync(Spec, request);
            Assert.NotEmpty(result.Data);
        }
        Assert.True(runtime.Tts.IsEmpty);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task PolicyChecksRunBeforeReferenceDecodingBackendCreationOrCacheLookup()
    {
        using InferenceEngine engine = new("cuda:61331");
        MemoryPolicy policy = new() { Devices = ["cuda:61332"] };
        SpeechRequest request = Work with { Memory = policy, Reference = new AudioClip { Data = [1] } };
        Assert.Contains("allowed", Assert.Throws<ArgumentException>(() => engine.Speech.Validate(Spec, request)).Message);
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Speech.SynthesizeAsync(Spec, request));
        Assert.Throws<ArgumentException>(() => engine.Speech.SynthesizeStreamAsync(Spec, request));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Memory = policy }));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Speech.OpenDuplexAsync(Spec, new() { Memory = policy }));
        using InferenceEngine cpu = new("cpu", new EngineOptions { Memory = new() { Retention = "unload" } });
        await Assert.ThrowsAsync<NotSupportedException>(() => cpu.Speech.OpenSynthesizerAsync(Spec));
        await Assert.ThrowsAsync<NotSupportedException>(() => cpu.Speech.SynthesizeAsync(Spec, Work with { Memory = new() { RamLimit = "1GiB" } }));
        await Assert.ThrowsAsync<NotSupportedException>(() => cpu.Speech.SynthesizeAsync(Spec, Work with { Memory = new() { Mode = "split" } }));
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Speech.SynthesizeAsync(Spec, Work with { Memory = new() { VramLimit = "1GiB" } }));
    }
}
