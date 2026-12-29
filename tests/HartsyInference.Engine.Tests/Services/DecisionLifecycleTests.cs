using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Exercise the engine's decision cache at open, score, release and shutdown boundaries.</summary>
public sealed class DecisionLifecycleTests
{
    private static readonly ModelSpec Spec = new() { Requested = "test", Modality = Modality.Decision, LocalPath = AppContext.BaseDirectory };
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(15);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task FreeDrainsOpeningAndScoringThenReloads(bool duringOpen)
    {
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Task? free = null;
        int loads = 0;
        Probe first = new(() =>
        {
            if (!duringOpen) free = StartRelease(engine.FreeMemory);
        });
        Probe replacement = new();
        service.Opener = (_, _) =>
        {
            if (++loads > 1) return replacement;
            if (duringOpen) free = StartRelease(engine.FreeMemory);
            return first;
        };

        Assert.Equal("ok", await service.DecideAsync(Spec, "{}"));
        Assert.NotNull(free);
        await free.WaitAsync(Deadline);
        Assert.Equal(1, first.Disposals);
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}").WaitAsync(Deadline));
        Assert.Equal(1, replacement.Decisions);
        Assert.Equal(2, loads);
    }

    [Fact]
    public async Task FreeTimesOutWithoutDisposingAnActiveModel()
    {
        using InferenceEngine engine = new("cpu") { DeviceReleaseWait = TimeSpan.Zero };
        DecisionService service = (DecisionService)engine.Decisions;
        Probe model = new(engine.FreeMemory);
        service.Opener = (_, _) => model;
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}"));
        Assert.Equal(0, model.Disposals);
        engine.FreeMemory();
        Assert.Equal(1, model.Disposals);
    }

    [Fact]
    public async Task CancelledDeviceWaitReleasesTheDecisionSlot()
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("decision").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, TestDevice>();
        using InferenceEngine engine = new(backend, "cuda:61248");
        DecisionService service = (DecisionService)engine.Decisions;
        int loads = 0;
        service.Opener = (_, _) =>
        {
            loads++;
            return new Probe();
        };
        using (DeviceGate.Acquire(backend))
        {
            using CancellationTokenSource stop = new();
            Task queued = service.DecideAsync(Spec, "{}", stop.Token);
            Assert.False(queued.IsCompleted);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queued.WaitAsync(Deadline));
            Assert.Equal(0, loads);
        }
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}").WaitAsync(Deadline));
        Assert.Equal(1, loads);
    }

    [Fact]
    public async Task ShutdownCancelsDeviceAdmissionBeforeTeardown()
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("decision").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, TestDevice>();
        InferenceEngine engine = new(backend, "cuda:61248") { DeviceReleaseWait = TimeSpan.Zero };
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) => throw new InvalidOperationException("The request must never open the model.");
        using IDisposable occupied = DeviceGate.Acquire(backend);
        Task queued = service.DecideAsync(Spec, "{}");
        Assert.False(queued.IsCompleted);
        await Task.Run(engine.Dispose).WaitAsync(Deadline);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => queued.WaitAsync(Deadline));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ResetInterruptsDeviceAdmissionAndReopensForTheNextRequest(bool placement)
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("decision").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, TestDevice>();
        // The injected device is busy. The engine constructs a real CPU backend after releasing that device.
        using InferenceEngine engine = new(backend, "cpu") { DeviceReleaseWait = TimeSpan.Zero };
        DecisionService service = (DecisionService)engine.Decisions;
        Probe model = new();
        service.Opener = (_, _) => model;
        using IDisposable occupied = DeviceGate.Acquire(backend);
        Task queued = service.DecideAsync(Spec, "{}");
        Assert.False(queued.IsCompleted);
        await Task.Run(() =>
        {
            if (placement) engine.SetPlacement(new PlacementConfig { TextEncoderDevice = "cpu" });
            else engine.SetBackend("cpu");
        }).WaitAsync(Deadline);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queued.WaitAsync(Deadline));
        Assert.Equal(0, model.Decisions);
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}").WaitAsync(Deadline));
        Assert.Equal(1, model.Decisions);
    }

    [Fact]
    public async Task RequestDuringDeviceSweepWaitsAndOpensANewModel()
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("decision").With(EngineKnobs.SameGpuConcurrent, true));
        IBackend backend = DispatchProxy.Create<IBackend, TestDevice>();
        using InferenceEngine engine = new(backend, "cuda:61248");
        DecisionService service = (DecisionService)engine.Decisions;
        int loads = 0;
        Probe first = new();
        Probe second = new();
        service.Opener = (_, _) => ++loads == 1 ? first : second;
        await service.DecideAsync(Spec, "{}");
        Task<string>? pending = null;
        bool waited = false;
        ((TestDevice)backend).Sweep = () =>
        {
            pending = service.DecideAsync(Spec, "{}");
            waited = !pending.IsCompleted && first.Disposals == 1 && loads == 1;
        };
        engine.FreeMemory();
        Assert.True(waited);
        Assert.NotNull(pending);
        Assert.Equal("ok", await pending.WaitAsync(Deadline));
        Assert.Equal(1, second.Decisions);
        Assert.Equal(2, loads);
    }

    [Fact]
    public async Task ConcurrentRequestsOpenOnceAndCancelledWaitersDoNotScore()
    {
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        using ManualResetEventSlim resume = new();
        TaskCompletionSource opening = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Probe model = new();
        int opens = 0;
        service.Opener = (_, _) =>
        {
            Interlocked.Increment(ref opens);
            opening.SetResult();
            if (!resume.Wait(Deadline)) throw new TimeoutException();
            return model;
        };
        Task<string> first = Task.Run(() => service.DecideAsync(Spec, "{}"));
        await opening.Task.WaitAsync(Deadline);
        Task<string> second;
        try
        {
            second = service.DecideAsync(Spec, "{}");
            Assert.False(second.IsCompleted);
            using CancellationTokenSource stop = new();
            Task queued = service.DecideAsync(Spec, "{}", stop.Token);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queued.WaitAsync(Deadline));
        }
        finally
        {
            resume.Set();
        }
        await Task.WhenAll(first, second).WaitAsync(Deadline);
        Assert.Equal(1, opens);
        Assert.Equal(2, model.Decisions);
    }

    [Theory]
    [InlineData("keep")]
    [InlineData("unload")]
    public async Task CancelledLoadDisposesWithoutPublishingOrScoring(string retention)
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { Retention = retention } });
        DecisionService service = (DecisionService)engine.Decisions;
        using CancellationTokenSource stop = new();
        Probe cancelled = new(release: () => throw new IOException("injected cleanup failure"));
        Probe replacement = new();
        service.Opener = (_, _) =>
        {
            if (stop.IsCancellationRequested) return replacement;
            stop.Cancel();
            return cancelled;
        };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => service.DecideAsync(Spec, "{}", stop.Token));
        Assert.Equal(1, cancelled.Disposals);
        Assert.Equal(0, cancelled.Decisions);
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}").WaitAsync(Deadline));
        Assert.Equal(1, replacement.Decisions);
    }

    [Fact]
    public async Task FailedReleaseDrainsAllCachedModelsAndAllowsRetry()
    {
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Probe broken = new(release: () => throw new IOException("injected"));
        Probe other = new();
        Probe replacement = new();
        Queue<Probe> models = new([broken, other, replacement]);
        service.Opener = (_, _) => models.Dequeue();
        await service.DecideAsync(Spec, "{}");
        await service.DecideAsync(Spec with { LocalPath = Path.Combine(AppContext.BaseDirectory, "other", "model.safetensors") }, "{}");
        AggregateException error = Assert.Throws<AggregateException>(service.Dispose);
        Assert.IsType<IOException>(Assert.Single(error.InnerExceptions));
        Assert.Equal(1, broken.Disposals);
        Assert.Equal(1, other.Disposals);
        await service.DecideAsync(Spec, "{}").WaitAsync(Deadline);
        Assert.Equal(1, replacement.Decisions);
    }

    [Fact]
    public async Task ShutdownDrainsTheActiveDecisionAndRejectsQueuedWork()
    {
        InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Task? shutdown = null;
        Task? queued = null;
        int attempts = 0;
        Probe model = new(() =>
        {
            Assert.Equal(1, ++attempts);
            queued = service.DecideAsync(Spec, "{}");
            Assert.False(queued.IsCompleted);
            shutdown = StartRelease(engine.Dispose);
        });
        service.Opener = (_, _) => model;
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}"));
        Assert.NotNull(queued);
        Assert.NotNull(shutdown);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => queued.WaitAsync(Deadline));
        await shutdown.WaitAsync(Deadline);
        Assert.Equal(1, model.Decisions);
        Assert.Equal(1, model.Disposals);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => service.DecideAsync(Spec, "{}"));
    }

    /// <summary>Start a synchronous release in the middle of a decision. Wait until the release thread
    /// actually blocks, so a thread that has not yet started cannot count as evidence that the model survived.</summary>
    internal static Task StartRelease(Action release)
    {
        TaskCompletionSource completed = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Thread thread = new(() =>
        {
            try
            {
                release();
                completed.SetResult();
            }
            catch (Exception error)
            {
                completed.SetException(error);
            }
        }) { IsBackground = true };
        thread.Start();
        Assert.True(SpinWait.SpinUntil(() => completed.Task.IsCompleted || thread.ThreadState.HasFlag(ThreadState.WaitSleepJoin), Deadline));
        Assert.False(completed.Task.IsCompleted, "Release returned during the decision.");
        return completed.Task;
    }

    private sealed class Probe(Action? score = null, Action? release = null) : IDecisionPipeline
    {
        internal int Decisions { get; private set; }
        internal int Disposals { get; private set; }

        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
        {
            score?.Invoke();
            Assert.Equal(0, Disposals);
            Decisions++;
            return "ok";
        }

        public void Dispose()
        {
            Disposals++;
            release?.Invoke();
        }
    }

    /// <summary>Give the process-wide device gate a unique test ordinal without opening a native context.</summary>
    public class TestDevice : DispatchProxy
    {
        internal Action? Sweep { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == nameof(IBackend.FreeAllDeviceMemory)) Sweep?.Invoke();
            return targetMethod?.Name switch
            {
                "get_Device" => DeviceKind.Cuda(61248),
                "get_DeviceKey" => "cuda:61248",
                "Dispose" or "FreeAllDeviceMemory" or "TrimMemoryPool" or "RefuseNewOps" => null,
                _ => throw new NotSupportedException(targetMethod?.Name),
            };
        }
    }
}
