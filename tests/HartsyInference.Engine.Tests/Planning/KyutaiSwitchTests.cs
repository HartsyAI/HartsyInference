using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Admission for a CPU speech request switching away from another idle audio runner.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class KyutaiSwitchTests
{
    private const string Incoming = "kyutai/tts-1.6b-en_fr";
    private static readonly AudioLoadProfile Speech = new(4000, 80, 0, 20);
    private static readonly AudioLoadProfile Prior = new(4000, 40, 0, 0) { SourceBufferBytes = 200 };

    [Fact]
    public async Task PreviewReportsOnlyEligiblePrivateBytesWithoutDisposingEitherRunner()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        using InferenceEngine engine = Cpu();
        Runner retained = new("retained", Prior), idle = new("idle", Prior), current = new(Incoming, Speech);
        await retained.RunAsync(engine, new MemoryPolicy { Retention = "keep" });
        await idle.RunAsync(engine);
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, 60 + idle.Disposals * 40, 100);
        engine.SpeechInternal.KyutaiInventory = static () => new KyutaiTtsHostProfile(4000, 80, 80, 0, 20);
        engine.SpeechInternal.KyutaiVoiceBytes = static _ => 0;
        engine.SpeechInternal.KyutaiFrameBudget = static _ => null;
        ModelSpec spec = new() { Modality = Modality.Speech, Requested = "kyutaitts" };

        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Contains("idle audio models", fit.Reason);
        Assert.Equal(40, fit.Audio!.ReclaimableHostBytes);
        Assert.Equal(60, fit.Audio.AvailableHostBytes);
        Assert.Equal(100, fit.Audio.RequiredHostBytes);
        MemoryFit strict = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Memory = new() { AllowFallback = false } });
        Assert.Equal(MemoryFitVerdict.Infeasible, strict.Verdict);
        Assert.Equal(0, strict.Audio!.ReclaimableHostBytes);
        Assert.Equal(0, idle.Disposals + retained.Disposals);
        Assert.True(engine.AudioRuntime.Tts.IsResident(idle.Key));
        Assert.True(engine.AudioRuntime.Tts.IsResident(retained.Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

        await current.RunAsync(engine);
        Assert.Equal(1, idle.Disposals);
        Assert.Equal(0, retained.Disposals);
        Assert.True(engine.AudioRuntime.Tts.IsResident(retained.Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task SwitchRechecksTheLimitingResourceAfterReleasingAnIdleRunner(bool shortOfRam)
    {
        using InferenceEngine engine = Cpu();
        Runner larger = new("larger", Prior with { MaterializedBytes = 70 });
        Runner old = new("prior", Prior), current = new(Incoming, Speech);
        await larger.RunAsync(engine);
        await old.RunAsync(engine);
        engine.HostMemoryProbe = () =>
        {
            long free = 60 + old.Disposals * 40;
            return new HostMemoryReading(1000, shortOfRam ? free : 100, shortOfRam ? 100 : free);
        };

        await current.RunAsync(engine);

        Assert.Equal(1, old.Disposals);
        Assert.False(engine.AudioRuntime.Tts.IsResident(old.Key));
        Assert.Equal(0, larger.Disposals);
        Assert.True(engine.AudioRuntime.Tts.IsResident(larger.Key));
        Assert.Equal(1, current.Loads);
        Assert.True(engine.AudioRuntime.Tts.IsResident(Incoming));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(39)]
    public async Task EstimatedPrivateBytesCannotSubstituteForAnObservedRelease(int actualGain)
    {
        using InferenceEngine engine = Cpu();
        Runner old = new("prior", Prior), current = new(Incoming, Speech);
        await old.RunAsync(engine);
        engine.HostMemoryProbe = () => new HostMemoryReading(1000, 100, 60 + old.Disposals * actualGain);

        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => current.RunAsync(engine));

        Assert.Equal(1, old.Disposals);
        Assert.Equal(100, refusal.RequiredBytes);
        Assert.Equal(60L + actualGain, refusal.AvailableBytes);
        Assert.Equal(0, current.Loads);
        Assert.False(engine.AudioRuntime.Tts.IsResident(Incoming));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData("keep")]
    [InlineData("prior-keep")]
    [InlineData("no-fallback")]
    [InlineData("pinned")]
    [InlineData("no-window")]
    public async Task RefusedSwitchPreservesThePriorRunnerWhenReclamationIsDisabled(string constraint)
    {
        using InferenceEngine engine = Cpu();
        Runner old = new("prior", Prior), current = new(Incoming, Speech);
        await old.RunAsync(engine, constraint == "prior-keep" ? new MemoryPolicy { Retention = "keep" } : null);
        using IDisposable? pin = constraint == "pinned" ? engine.AudioRuntime.Tts.Pin(old.Key) : null;
        MemoryPolicy? policy = constraint switch
        {
            "keep" => new() { Retention = "keep" },
            "no-fallback" => new() { AllowFallback = false },
            _ => null,
        };
        engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 60, 100);

        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => current.RunAsync(engine, policy, withWindow: constraint != "no-window"));

        Assert.True(engine.AudioRuntime.Tts.IsResident(old.Key));
        Assert.Equal(0, old.Disposals);
        Assert.Equal(0, current.Loads);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task WarmRequestCannotReclaimItsOwnWeightsToFundDecoding()
    {
        using InferenceEngine engine = Cpu();
        Runner current = new(Incoming, Speech);
        await current.RunAsync(engine);
        engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 19, 100);

        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => current.RunAsync(engine));

        Assert.Equal(20, refusal.RequiredBytes);
        Assert.True(engine.AudioRuntime.Tts.IsResident(Incoming));
        Assert.Equal(0, current.Disposals);
        Assert.Equal(1, current.Loads);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task InadequateCombinedPrivateBytesPreserveBothIdleRunners()
    {
        using InferenceEngine engine = Cpu();
        Runner first = new("first", Prior), second = new("second", Prior), current = new(Incoming, Speech);
        await first.RunAsync(engine);
        await second.RunAsync(engine);
        // Both could fix RAM. Even together they fall one byte short on commit.
        // Mapped pages and cold source buffers cannot count as retained private allocations.
        engine.HostMemoryProbe = static () => new HostMemoryReading(1000, 80, 19);

        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => current.RunAsync(engine));

        Assert.True(engine.AudioRuntime.Tts.IsResident(first.Key));
        Assert.True(engine.AudioRuntime.Tts.IsResident(second.Key));
        Assert.Equal(0, first.Disposals + second.Disposals);
        Assert.Equal(0, current.Loads);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    private static InferenceEngine Cpu()
    {
        InferenceEngine engine = new("cpu") { HostMemoryProbe = static () => new HostMemoryReading(1000, 500, 500) };
        // Keep the general low-RAM sweep inactive to isolate the request's own host and commit admission.
        engine.AudioRuntime.HostRoomProbe = static () => 64L << 30;
        return engine;
    }

    private sealed class Runner(string key, AudioLoadProfile profile) : IDisposable
    {
        internal string Key { get; } = key;
        internal int Loads { get; private set; }
        internal int Disposals { get; private set; }

        internal Task RunAsync(InferenceEngine engine, MemoryPolicy? policy = null, bool withWindow = true)
        {
            AudioRuntime runtime = engine.AudioRuntime;
            AudioHostWindow? window = withWindow ? new(engine.HostMemoryProbe, static weights => weights) : null;
            AudioJob job = new(runtime.Tts, Key) { Memory = policy, ReadProfile = () => profile, HostWindow = window };
            return runtime.RunWithLoadAsync(engine.Backend, job, async (ct, loaded) =>
            {
                ITtsRunner runner = await runtime.Tts.GetOrLoadAsync(Key, _ =>
                {
                    Loads++;
                    window?.BeforeLoad(profile);
                    TtsRunner fake = new(24000, (_, _) => [0.25f], this);
                    return Task.FromResult<ITtsRunner>(window?.BeforePublish(fake) ?? fake);
                }, ct);
                loaded();
                return runner;
            }, CancellationToken.None);
        }

        public void Dispose() => Disposals++;
    }
}
