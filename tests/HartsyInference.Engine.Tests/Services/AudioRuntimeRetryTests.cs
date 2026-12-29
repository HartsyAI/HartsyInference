using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Which out-of-VRAM failures earn the one repeat of a whole audio run: every one, except the one a stage raises after it already tried its smallest memory plan when no other model could be unloaded and the next run would plan the same. No GPU and no weights.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class AudioRuntimeRetryTests
{
    private readonly string _key = "retry-" + Guid.NewGuid().ToString("N");

    private static OutOfVramException Final(Exception? inner = null)
    {
        const string message = "The decode stage ran out of VRAM on parts of 128 latent frames.";
        return inner is null ? new OutOfVramException(message) { RetryCannotHelp = true } : new OutOfVramException(message, inner) { RetryCannotHelp = true };
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AFinalFailureWithNothingToUnloadRunsTheWorkOnce(bool wrapped)
    {
        OutOfVramException final = Final(new OutOfVramException(1 << 30, 1 << 20));
        Exception thrown = wrapped ? new AggregateException(new InvalidOperationException("worker failed", final)) : final;
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        Exception caught = await Assert.ThrowsAnyAsync<Exception>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Mdx, _key),
            _ => { runs++; return Task.FromException<int>(thrown); }, CancellationToken.None));

        Assert.Same(thrown, caught);
        Assert.Equal(1, runs);
    }

    /// <summary>The other model held the memory the smallest part was refused: without it the same song fits.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AFinalFailureWithAnotherModelLoadedUnloadsItAndRunsAgain(bool wrapped)
    {
        AudioRuntime runtime = new() { HostRoomProbe = static () => long.MaxValue };
        using CpuBackend backend = new();
        IdleRunner other = await Load(runtime, "other");
        int runs = 0;

        int result = await runtime.RunAsync(backend, new AudioJob(runtime.Mdx, _key), _ =>
        {
            runs++;
            return other.Disposed ? Task.FromResult(42) : Task.FromException<int>(wrapped ? new InvalidOperationException("worker failed", Final()) : Final());
        }, CancellationToken.None);

        Assert.Equal(42, result);
        Assert.Equal(2, runs);
        Assert.False(runtime.Music.IsResident("other"));
    }

    [Fact]
    public async Task AFinalFailureDoesNotCountAPinnedModelOrTheJobsOwnAsRoom()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        IdleRunner pinned = await Load(runtime, "pinned"), own = await Load(runtime, _key);
        using IDisposable pin = runtime.Music.Pin("pinned");
        int runs = 0;

        await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Music, _key),
            _ => { runs++; return Task.FromException<int>(Final()); }, CancellationToken.None));

        Assert.Equal(1, runs);
        Assert.False(pinned.Disposed);
        Assert.False(own.Disposed);
    }

    /// <summary>The model held every stage on the device when its smallest part was refused; the repeat holds one at a time. Nothing else is loaded.</summary>
    [Fact]
    public async Task AFinalFailureOfAResidentRunIsRepeatedWithTheStagesOneAtATime()
    {
        AudioRuntime runtime = new();
        using CpuBackend cpu = new();
        IBackend backend = ForwardingBackend.Create(cpu, intercept: RoomyBackend.Create(), intercepted: new HashSet<string>(StringComparer.Ordinal) { "GetVramInfo" });
        StageResidency residency = new(() => [], preloadResident: false);
        List<StagePlacement> placements = [];

        int result = await runtime.RunAsync(backend, new AudioJob(runtime.Mdx, _key), _ =>
        {
            StagePlacement placement = residency.Plan(backend, StageResidencyRequest.Auto, 100);
            placements.Add(placement);
            if (placement != StagePlacement.Resident) return Task.FromResult(42);
            OutOfVramException final = Final();
            residency.Fail(backend, placement, final);
            return Task.FromException<int>(final);
        }, CancellationToken.None);

        Assert.Equal(42, result);
        Assert.Equal([StagePlacement.Resident, StagePlacement.Sequential], placements);
    }

    [Fact]
    public async Task AnOrdinaryOutOfVramFailureInAnEarlierStageStillRetriesOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        int result = await runtime.RunAsync(backend, new AudioJob(runtime.Mdx, _key), _ =>
        {
            runs++;
            return runs == 1 ? Task.FromException<int>(new OutOfVramException(1 << 30, 1 << 20)) : Task.FromResult(42);
        }, CancellationToken.None);

        Assert.Equal(42, result);
        Assert.Equal(2, runs);
    }

    [Fact]
    public async Task ARetryThatThenReachesTheFinalFailureStopsThere()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        OutOfVramException caught = await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Mdx, _key), _ =>
        {
            runs++;
            return Task.FromException<int>(runs == 1 ? new OutOfVramException(1 << 30, 1 << 20) : Final());
        }, CancellationToken.None));

        Assert.True(caught.RetryCannotHelp);
        Assert.Equal(2, runs);
    }

    [Fact]
    public async Task AnOrdinaryOutOfVramFailureIsRetriedOnlyOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Mdx, _key),
            _ => { runs++; return Task.FromException<int>(new OutOfVramException(1 << 30, 1 << 20)); }, CancellationToken.None));

        Assert.Equal(2, runs);
    }

    [Fact]
    public async Task AStreamThatFailsWithTheFinalFailureBeforeItsFirstItemIsOpenedOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int opened = 0;

        await Assert.ThrowsAsync<OutOfVramException>(async () =>
        {
            await foreach (int _ in runtime.RunStreamAsync(backend, new AudioJob(runtime.Mdx, _key), _ => Stream(() => opened++, Final()), CancellationToken.None))
            {
            }
        });

        Assert.Equal(1, opened);
    }

    [Fact]
    public async Task AStreamThatFailsWithTheFinalFailureIsOpenedAgainOnceAnotherModelIsUnloaded()
    {
        AudioRuntime runtime = new() { HostRoomProbe = static () => long.MaxValue };
        using CpuBackend backend = new();
        IdleRunner other = await Load(runtime, "other");
        int opened = 0;

        await Assert.ThrowsAsync<OutOfVramException>(async () =>
        {
            await foreach (int _ in runtime.RunStreamAsync(backend, new AudioJob(runtime.Mdx, _key), _ => Stream(() => opened++, Final()), CancellationToken.None))
            {
            }
        });

        Assert.Equal(2, opened);
        Assert.True(other.Disposed);
    }

    [Fact]
    public async Task AStreamThatRunsOutOfVramInAnOrdinaryWayIsOpenedAgainOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int opened = 0;

        await Assert.ThrowsAsync<OutOfVramException>(async () =>
        {
            await foreach (int _ in runtime.RunStreamAsync(backend, new AudioJob(runtime.Mdx, _key),
                _ => Stream(() => opened++, new OutOfVramException(1 << 30, 1 << 20)), CancellationToken.None))
            {
            }
        });

        Assert.Equal(2, opened);
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData(0L, true)]
    public async Task AudioSwitchEvictsOnlyIdleUnpinnedModelsUnderReportedPressure(long? room, bool evicts)
    {
        AudioRuntime runtime = new() { HostRoomProbe = () => room };
        using CpuBackend backend = new();
        IdleRunner idle = await Load(runtime, "idle");
        IdleRunner guarded = await Load(runtime, "guarded");
        using IDisposable pin = runtime.Music.Pin("guarded");
        await runtime.RunAsync(backend, new AudioJob(runtime.Mdx, _key), _ => Task.FromResult(1), CancellationToken.None);
        Assert.Equal(evicts, idle.Disposed);
        Assert.False(guarded.Disposed);
    }

    [Theory]
    [InlineData(true, false, 0)]
    [InlineData(false, true, 0)]
    [InlineData(false, false, 1)]
    public async Task AudioEvictionSweepsOnlyWhenNoOtherPipelineOwnsWeights(bool imageResident, bool pinned, int sweeps)
    {
        AudioRuntime runtime = new() { HostRoomProbe = static () => 0L, OtherPipelinesResident = () => imageResident };
        using IBackend backend = DispatchProxy.Create<IBackend, SweepBackend>();
        IdleRunner former = await Load(runtime, "former");
        IdleRunner survivor = await Load(runtime, "survivor");
        using IDisposable? pin = pinned ? runtime.Music.Pin("survivor") : null;
        await runtime.RunAsync(backend, new AudioJob(runtime.Mdx, _key), _ => Task.FromResult(1), CancellationToken.None);
        Assert.True(former.Disposed);
        Assert.Equal(!pinned, survivor.Disposed);
        Assert.Equal(sweeps, ((SweepBackend)backend).Sweeps);
    }

    [Fact]
    public async Task ImageFailureDoesNotSweepResidentAudioWeights()
    {
        IBackend backend = DispatchProxy.Create<IBackend, SweepBackend>();
        using InferenceEngine engine = new(backend, "cpu");
        IdleRunner audio = await Load(engine.AudioRuntime, "resident");
        Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw new OutOfVramException(1, 0)));
        Assert.False(audio.Disposed);
        Assert.Equal(0, ((SweepBackend)backend).Sweeps);
    }

    [Fact]
    public void SecondaryAdmissionRefusalPreservesPrimaryButDriverFailuresStillSweep()
    {
        IBackend backend = DispatchProxy.Create<IBackend, SweepBackend>();
        using InferenceEngine engine = new(backend, "cpu");
        string key = "secondary-" + Guid.NewGuid().ToString("N");
        using MemoryReservation pending = MemoryReservation.Acquire([new MemoryClaim(key, 1, 4096)]);
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup(() =>
            MemoryReservation.Acquire([new MemoryClaim(key, 4096, 4096)])));
        Assert.Equal(4096, refusal.RequestedBytes);
        Assert.Equal(4095, refusal.AvailableBytes);
        Assert.True(refusal.RetryCannotHelp);
        Assert.Equal(4095, MemoryReservation.Available(key, 4096));
        Assert.Throws<AggregateException>(() => engine.GenerateWithVramCleanup<int>(() =>
            throw new AggregateException(refusal, new InvalidOperationException())));
        Assert.Equal(0, ((SweepBackend)backend).Sweeps);

        OutOfVramException driver = new(4096, 0) { RetryCannotHelp = true };
        Assert.Throws<AggregateException>(() => engine.GenerateWithVramCleanup<int>(() =>
            throw new AggregateException(refusal, driver)));
        Assert.Equal(1, ((SweepBackend)backend).Sweeps);
    }

    /// <summary>Counts device-wide releases without opening a GPU context.</summary>
    public class SweepBackend : DispatchProxy
    {
        private readonly IBackend _host = new CpuBackend();
        internal DeviceKind Device { get; set; } = DeviceKind.Cpu;
        internal int Sweeps { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device") return Device;
            if (targetMethod?.Name == "FreeAllDeviceMemory") Sweeps++;
            return targetMethod?.Invoke(_host, args);
        }
    }

    private static async Task<IdleRunner> Load(AudioRuntime runtime, string key)
    {
        IdleRunner runner = new();
        await runtime.Music.GetOrLoadAsync(key, _ => Task.FromResult<IMusicRunner>(runner), CancellationToken.None);
        return runner;
    }

    /// <summary>A loaded model that does nothing but remember whether it was unloaded.</summary>
    private sealed class IdleRunner : IMusicRunner
    {
        public bool Disposed { get; private set; }

        public int SampleRate => 48_000;

        public MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel) => throw new NotSupportedException();

        public ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel) => null;

        public ScorePlanResult? Budget(MusicRequest request) => null;

        public void Dispose() => Disposed = true;
    }

    /// <summary>Answers the one intercepted member: a device with plenty of memory.</summary>
    public class RoomyBackend : DispatchProxy
    {
        internal static IBackend Create() => DispatchProxy.Create<IBackend, RoomyBackend>();

        /// <inheritdoc/>
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => (1L << 40, 1L << 40);
    }

    private static async IAsyncEnumerable<int> Stream(Action opened, Exception failure)
    {
        opened();
        await Task.Yield();
        throw failure;
#pragma warning disable CS0162
        yield break;
#pragma warning restore CS0162
    }
}
