using System.Collections.Concurrent;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>CPU admission for Kyutai's shared speech runner without any model files or tokenizer.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class KyutaiTtsAdmissionTests
{
    private const string Key = "kyutai/tts-1.6b-en_fr";
    private static readonly ModelSpec Spec = new() { Modality = Modality.Speech, Requested = "kyutaitts" };
    private static readonly SpeechRequest Work = new() { Text = "Ready." };

    // The temporary conversion overlaps the weights but ends before decoding.
    private static readonly KyutaiTtsHostProfile Profile = new(4000, 200, 500, 0, 100);

    private static InferenceEngine Cpu()
    {
        InferenceEngine engine = new("cpu") { HostMemoryProbe = static () => new HostMemoryReading(1000, 500, 500) };
        engine.SpeechInternal.KyutaiInventory = static () => Profile;
        engine.SpeechInternal.KyutaiVoiceBytes = static _ => 0;
        engine.SpeechInternal.KyutaiFrameBudget = static _ => null;
        return engine;
    }

    [Fact]
    public async Task SpeechTextRequiresASpeechPreviewAndANonemptyUtterance()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        MemoryEstimateRequest estimate = new(1, 1) { SpeechText = "Ready." };
        await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(Spec, estimate with { SpeechText = "  " }));
        ModelSpec other = new() { Modality = Modality.Transcribe, Requested = "whisper:tiny" };
        await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(other, estimate));
    }

    [Fact]
    public async Task RequestedUtteranceAndVoiceSetTheDecodePeakWithoutExposingSpeechInDiagnostics()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        const string voice = "voice-donations/0a67_enhanced.wav", text = "Private utterance for the numeric fixture.";
        const int frames = 41, voiceFrames = 3, voiceBytes = voiceFrames * 512 * sizeof(float);
        long cache = KyutaiTtsHostProfile.CacheBytes(voiceFrames, frames);
        long required = Profile.OwnedBytes + voiceBytes + cache;
        engine.HostMemoryProbe = static () => new HostMemoryReading(8L << 30, 4L << 30, 4L << 30);
        engine.SpeechInternal.KyutaiInventory = static () => Profile with { DecodeCacheBytes = 0 };
        engine.SpeechInternal.KyutaiVoiceBytes = selected => selected == voice ? voiceBytes : 0;
        engine.SpeechInternal.KyutaiFrameBudget = input => input == text ? frames : null;
        ConcurrentQueue<string> log = new();
        LogLevel previous = Logs.MinLevel;
        Logs.MinLevel = LogLevel.Verbose;
        Logs.SetLogger((_, message) => log.Enqueue(message));
        try
        {
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Voice = voice, SpeechText = text });
            Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
            Assert.Equal(cache, fit.Audio!.DecodeCacheBytes);
            Assert.Equal(voiceBytes, fit.Audio.VoiceBytes);
            Assert.Equal(frames, fit.Audio.SpeechFrames);
            Assert.Equal(required, fit.Audio.RequiredHostBytes);
            Assert.DoesNotContain(text, fit.Reason);

            engine.HostMemoryProbe = static () => new HostMemoryReading(8L << 30, 4L << 30, 0);
            OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
                engine.Speech.SynthesizeAsync(Spec, Work with { Text = text, Voice = voice }));
            Assert.Equal(required, refusal.RequiredBytes);
            Assert.DoesNotContain(text, refusal.Message);
            Assert.DoesNotContain(log, message => message.Contains(text, StringComparison.Ordinal));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        finally
        {
            Logs.MinLevel = previous;
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
    }

    [Fact]
    public async Task UnverifiedHeaderAndNonCpuPlansStayUnknown()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine cpu = Cpu();
        cpu.SpeechInternal.KyutaiInventory = static () => null;
        MemoryFit missing = await cpu.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, missing.Verdict);
        Assert.Null(missing.Audio);
        Assert.Throws<NotSupportedException>(() => cpu.Speech.Validate(Spec, Work with { Memory = new() { RamLimit = "1" } }));

        using InferenceEngine gpu = new("cuda:61331");
        gpu.SpeechInternal.KyutaiInventory = static () => throw new InvalidOperationException("Unexpected CPU inventory");
        gpu.SpeechInternal.KyutaiVoiceBytes = static _ => throw new InvalidOperationException("Unexpected voice lookup");
        MemoryFit unsupported = await gpu.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, unsupported.Verdict);
        Assert.Null(unsupported.Audio);
    }

    [Theory]
    [InlineData(499, 500)]
    [InlineData(500, 499)]
    public async Task ColdConversionPeakRefusesAllSpeechEntrypointsBeforeLoading(long ram, long commit)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        MemoryFit boundary = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, boundary.Verdict);
        Assert.False(boundary.Audio!.Cached);
        Assert.Equal(4000, boundary.Audio.ColdMappedBytes);
        Assert.Equal(200, boundary.Audio.MaterializedBytes);
        Assert.Equal(300, boundary.Audio.LoadScratchBytes);
        Assert.Equal(100, boundary.Audio.DecodeCacheBytes);
        Assert.Equal(500, boundary.Audio.RequiredHostBytes);

        engine.HostMemoryProbe = () => new HostMemoryReading(1000, ram, commit);
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(ram, fit.Audio!.AvailableHostBytes);
        Assert.Equal(commit, fit.Audio.AvailableCommitBytes);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Speech.SynthesizeAsync(Spec, Work));
        Assert.Equal(fit.Audio.RequiredHostBytes, refusal.RequiredBytes);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(async () =>
        {
            await foreach (AudioChunk _ in engine.Speech.SynthesizeStreamAsync(Spec, Work)) Assert.Fail("Unexpected audio");
        });
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Speech.OpenSynthesizerAsync(Spec));
        Assert.True(engine.AudioRuntime.Tts.IsEmpty);
        Assert.False(engine.AudioRuntime.Tts.IsPinned(Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false, "499", 500)]
    [InlineData(true, "299", 300)]
    public async Task HardLimitIncludesOwnedWeightsEvenWhenLiveFreeMemoryAlreadyExcludesThem(bool cached, string limit, long required)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        if (cached) await WarmAsync(engine);
        MemoryPolicy memory = new() { RamLimit = limit, Retention = "unload" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Memory = memory });
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Speech.SynthesizeAsync(Spec, Work with { Memory = memory }));
        Assert.Equal(required, refusal.RequiredBytes);
        Assert.Equal(fit.Reason, refusal.Message);
        MemoryPolicy larger = new() { RamLimit = "1GiB" };
        MemoryFit partial = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Memory = larger });
        Assert.Equal(MemoryFitVerdict.Unknown, partial.Verdict);
        Assert.Contains("hard RAM cap", partial.Reason);
        Assert.Throws<NotSupportedException>(() => engine.Speech.Validate(Spec, Work with { Memory = larger }));
        Assert.Equal(cached, engine.AudioRuntime.Tts.IsResident(Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task CompetingCommitBlocksWarmUnloadAndAnEarlyStreamExitReleasesOnlyItsOwnClaims()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        await WarmAsync(engine);
        SpeechRequest unload = Work with { Memory = new() { Retention = "unload" } };
        using (MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim("commit", 1, 100)]))
        {
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Memory = unload.Memory });
            Assert.True(fit.Audio!.Cached);
            Assert.Equal(100, fit.Audio.RequiredHostBytes);
            Assert.Equal(99, fit.Audio.AvailableCommitBytes);
            Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
            OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Speech.SynthesizeAsync(Spec, unload));
            Assert.Equal(100, refusal.RequiredBytes);
            Assert.Equal((0L, 1L), MemoryReservation.PendingHost());
            Assert.True(engine.AudioRuntime.Tts.IsResident(Key));
        }
        await using (IAsyncEnumerator<AudioChunk> stream = engine.Speech.SynthesizeStreamAsync(Spec, unload).GetAsyncEnumerator())
        {
            Assert.True(await stream.MoveNextAsync());
            Assert.Equal((100L, 100L), MemoryReservation.PendingHost());
            Assert.True(engine.AudioRuntime.Tts.IsResident(Key));
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        Assert.True(engine.AudioRuntime.Tts.IsEmpty);
    }

    [Fact]
    public async Task LaterStreamPressureStopsBeforeTheNextDecodeWithoutReplayingTheFirstChunk()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        long needed = KyutaiTtsHostProfile.StreamChunkBytes(960, 1);
        long room = 1L << 30;
        int calls = 0, emitted = 0;
        async IAsyncEnumerable<AudioChunk> Stream(TtsJob job)
        {
            calls++;
            await Task.Yield();
            const int scheduled = 499;
            job.BeforeKyutaiGenerate!(125, scheduled);
            job.KyutaiCrossReady!(scheduled);
            long remaining = KyutaiTtsHostProfile.AfterCrossBytes(scheduled);
            Assert.Equal((remaining, remaining), MemoryReservation.PendingHost());
            job.KyutaiSelfReady!(scheduled);
            long depth = KyutaiTtsHostProfile.DepthBytes(scheduled);
            Assert.Equal((depth, depth), MemoryReservation.PendingHost());
            job.BeforeKyutaiChunk!(0, 6);
            job.KyutaiDecoded!(scheduled);
            Assert.Equal((depth, depth), MemoryReservation.PendingHost());
            yield return new AudioChunk([0.5f], 24000, 1, 0);
            room = needed - 1;
            job.BeforeKyutaiChunk(960, 1);
            Assert.Fail("The tail must not decode");
        }

        StreamingTtsRunner runner = new(24000, (_, _) => [], (_, job, _) => Stream(job));
        await WarmAsync(engine, runner);
        engine.HostMemoryProbe = () => new HostMemoryReading(2L << 30, room, room);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(async () =>
        {
            await foreach (AudioChunk chunk in engine.Speech.SynthesizeStreamAsync(Spec, Work))
            {
                emitted++;
                // Another engine can use all remaining room except the next per-frame depth cache.
                long spare = room - KyutaiTtsHostProfile.DepthBytes(499);
                using MemoryReservation other = MemoryReservation.Acquire(
                    [new MemoryClaim("host", spare, room), new MemoryClaim("commit", spare, room)]);
                Assert.Equal((room, room), MemoryReservation.PendingHost());
            }
        });
        Assert.Equal(needed, refusal.RequiredBytes);
        Assert.Equal(1, emitted);
        Assert.Equal(1, calls);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task AdditionalCachedVoicesCountAgainstTheAbsoluteLimitOnly()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        const int held = 4 * 512 * sizeof(float);
        StreamingTtsRunner runner = new(24000, (_, _) => [], (_, _, _) => throw new InvalidOperationException())
        {
            KyutaiRetainedVoiceBytes = static () => held,
            KyutaiCachedVoiceFrames = static _ => 1,
        };
        await WarmAsync(engine, runner);
        MemoryPolicy cap = new() { RamLimit = "8491" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Memory = cap });
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(held + 200, fit.Audio!.MaterializedBytes);
        Assert.Equal(100, fit.Audio.RequiredHostBytes);
        Assert.Equal(0, fit.Audio.VoiceBytes);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Speech.SynthesizeAsync(Spec, Work with { Memory = cap }));
        Assert.Equal(held + 300, refusal.RequiredBytes);
        Assert.Equal(fit.Reason, refusal.Message);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NewOrReplacedFilesMustWinAdmissionBeforeWeightConversion(bool missing)
    {
        using InferenceEngine engine = Cpu();
        bool published = false;
        using (AudioHostWindow window = new(engine.HostMemoryProbe, static weights => weights))
        {
            window.Begin(missing ? null : Profile.ToAudioLoadProfile(), false, _ => published = true, default);
            AudioLoadProfile changed = (Profile with { LoadPeakBytes = 501 }).ToAudioLoadProfile();
            OutOfHostMemoryException refusal = Assert.Throws<OutOfHostMemoryException>(() => window.BeforeLoad(changed));
            Assert.Equal(501, refusal.RequiredBytes);
            Assert.False(published);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task OpeningAWarmLeaseDoesNotRequireTheDefaultSpeakerOrDecodeRoom()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        await WarmAsync(engine);
        engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 0, 0);
        engine.SpeechInternal.KyutaiVoiceBytes = static _ => throw new InvalidOperationException("No voice selected yet");
        using ISynthesizerLease lease = await engine.Speech.OpenSynthesizerAsync(Spec);
        Assert.True(engine.AudioRuntime.Tts.IsPinned(Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RefusalBeforePublishingRollsBackColdRunnerAndClaims(bool canceled)
    {
        using InferenceEngine engine = Cpu();
        using CancellationTokenSource source = new();
        AudioRuntime runtime = engine.AudioRuntime;
        AudioHostWindow window = new(() => engine.HostMemoryProbe(), static weights => weights);
        AudioJob job = new(runtime.Tts, Key) { ReadProfile = static () => Profile.ToAudioLoadProfile(), HostWindow = window };
        int released = 0;
        Task<ITtsRunner> Load() => runtime.RunWithLoadAsync(engine.Backend, job, async (ct, loaded) =>
        {
            window.BeforeLoad(Profile.ToAudioLoadProfile());
            engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 100, 99);
            if (canceled) source.Cancel();
            ITtsRunner candidate = new StreamingTtsRunner(24000, (_, _) => [], (_, _, _) => throw new InvalidOperationException(),
                new Release(() => released++));
            return await runtime.Tts.GetOrLoadAsync(Key, _ => Task.FromResult(window.BeforePublish(candidate)), ct);
        }, source.Token);
        if (canceled) await Assert.ThrowsAnyAsync<OperationCanceledException>(Load);
        else await Assert.ThrowsAsync<OutOfHostMemoryException>(Load);
        Assert.Equal(1, released);
        Assert.True(runtime.Tts.IsEmpty);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    private sealed class Release(Action release) : IDisposable
    {
        public void Dispose() => release();
    }

    [Fact]
    public async Task LeaseRechecksEachCallAndRecoversAfterPressureWithoutKeepingAPermanentDecodeClaim()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        await WarmAsync(engine);
        using (ISynthesizerLease lease = await engine.Speech.OpenSynthesizerAsync(Spec))
        {
            Assert.True(engine.AudioRuntime.Tts.IsPinned(Key));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 99, 100);
            OutOfHostMemoryException refusal = Assert.Throws<OutOfHostMemoryException>(() => lease.Synthesize("Ready.", Work));
            Assert.Equal(100, refusal.RequiredBytes);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 100, 100);
            Assert.Equal(0.25f, Assert.Single(lease.Synthesize("Ready.", Work)));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        Assert.False(engine.AudioRuntime.Tts.IsPinned(Key));
        Assert.True(engine.AudioRuntime.Tts.IsResident(Key));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ResidentTokenizerAndVoiceDetermineTheWarmClaimAndBulkDecodeRechecksCommit(bool cachedVoice)
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        const int frames = 41, voiceFrames = 3, voiceBytes = voiceFrames * 512 * sizeof(float);
        const string voice = "voice-donations/0a67_enhanced.wav";
        long cache = KyutaiTtsHostProfile.CacheBytes(voiceFrames, frames);
        long warm = cache + (cachedVoice ? 0 : voiceBytes);
        long codec = KyutaiTtsHostProfile.CodecBytes(7);
        long commit = warm;
        bool decoding = false;
        StreamingTtsRunner runner = new(24000, (_, job) =>
        {
            Assert.Equal((warm, warm), MemoryReservation.PendingHost());
            if (!cachedVoice) job.BeforeKyutaiVoice!(voiceFrames);
            commit = cache;
            job.BeforeKyutaiGenerate!(voiceFrames, frames);
            Assert.Equal((cache, cache), MemoryReservation.PendingHost());
            job.KyutaiCrossReady!(frames);
            job.KyutaiSelfReady!(frames);
            long depth = KyutaiTtsHostProfile.DepthBytes(frames);
            Assert.Equal((depth, depth), MemoryReservation.PendingHost());
            commit = codec - 1;
            decoding = true;
            job.BeforeKyutaiDecode!(7);
            throw new InvalidOperationException("Unexpected bulk decode");
        }, (_, _, _) => throw new InvalidOperationException("Unexpected stream"))
        {
            KyutaiFrameBudget = input => input == Work.Text ? frames : throw new InvalidOperationException("Unexpected text"),
            KyutaiCachedVoiceFrames = selected => selected == voice && cachedVoice ? voiceFrames : null,
        };
        await WarmAsync(engine, runner);
        engine.HostMemoryProbe = () => new HostMemoryReading(8L << 30, 4L << 30, commit);
        engine.SpeechInternal.KyutaiFrameBudget = _ => throw new InvalidOperationException("Unexpected tokenizer read");
        engine.SpeechInternal.KyutaiVoiceBytes = selected => selected == voice && !cachedVoice
            ? voiceBytes : throw new InvalidOperationException("Unexpected voice read");
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Voice = voice, SpeechText = Work.Text });
        Assert.True(fit.Audio!.Cached);
        Assert.Equal(warm, fit.Audio.RequiredHostBytes);
        Assert.Equal(cachedVoice ? 0 : voiceBytes, fit.Audio.VoiceBytes);
        Assert.Equal(frames, fit.Audio.SpeechFrames);
        Assert.Equal(cache, fit.Audio.DecodeCacheBytes);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Speech.SynthesizeAsync(Spec, Work with { Voice = voice }));
        Assert.True(decoding);
        Assert.Equal(codec, refusal.RequiredBytes);
        Assert.True(engine.AudioRuntime.Tts.IsResident(Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    private static async Task WarmAsync(InferenceEngine engine, StreamingTtsRunner? replacement = null)
    {
        static async IAsyncEnumerable<AudioChunk> Stream()
        {
            await Task.Yield();
            try
            {
                yield return new AudioChunk([0.25f], 24000, 1, 0);
                yield return new AudioChunk([0.5f], 24000, 1, 1);
            }
            finally
            {
                Assert.Equal((100L, 100L), MemoryReservation.PendingHost());
            }
        }

        AudioRuntime runtime = engine.AudioRuntime;
        AudioHostWindow window = new(engine.HostMemoryProbe, static weights => weights);
        AudioJob job = new(runtime.Tts, Key) { ReadProfile = static () => Profile.ToAudioLoadProfile(), HostWindow = window };
        await runtime.RunWithLoadAsync(engine.Backend, job, async (ct, loaded) =>
        {
            Assert.Equal((500L, 500L), MemoryReservation.PendingHost());
            window.BeforeLoad(Profile.ToAudioLoadProfile());
            StreamingTtsRunner fake = replacement ?? new StreamingTtsRunner(24000, (_, _) =>
            {
                Assert.Equal((100L, 100L), MemoryReservation.PendingHost());
                return [0.25f];
            }, (_, _, _) => Stream());
            ITtsRunner runner = await runtime.Tts.GetOrLoadAsync(Key, _ => Task.FromResult<ITtsRunner>(fake), ct);
            loaded();
            Assert.Equal((100L, 100L), MemoryReservation.PendingHost());
            return runner;
        }, CancellationToken.None);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        engine.SpeechInternal.KyutaiInventory = static () => throw new InvalidOperationException("Unexpected disk reread");
        engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 100, 100);
    }
}
