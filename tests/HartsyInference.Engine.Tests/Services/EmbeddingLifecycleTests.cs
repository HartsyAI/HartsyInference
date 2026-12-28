using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Synchronize at the load, forward and device boundaries without a checkpoint or native GPU context.</summary>
public sealed class EmbeddingLifecycleTests
{
    private static readonly ModelSpec Spec = new() { Requested = "test", Modality = Modality.Embedding, LocalPath = "test.gguf" };
    private static readonly EmbeddingRequest Input = new() { Input = ["a", "bc"] };
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(10);

    [Fact]
    public async Task ConcurrentColdRequestsLoadOnceAndCancelledWaitersNeverRun()
    {
        using InferenceEngine engine = new("cpu");
        using ManualResetEventSlim resume = new();
        TaskCompletionSource loading = new(TaskCreationOptions.RunContinuationsAsynchronously);
        int loads = 0;
        Probe model = new();
        using EmbeddingService service = new(engine, _ =>
        {
            if (Interlocked.Increment(ref loads) == 1)
            {
                loading.SetResult();
                if (!resume.Wait(Deadline)) throw new TimeoutException();
            }
            return model;
        });
        Task<EmbeddingResult> first = Task.Run(() => service.GenerateAsync(Spec, Input));
        await loading.Task.WaitAsync(Deadline);
        Task<EmbeddingResult> second;
        try
        {
            second = service.GenerateAsync(Spec, Input);
            Assert.False(second.IsCompleted);
            using CancellationTokenSource stop = new();
            Task pending = service.GenerateAsync(Spec, Input, stop.Token);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pending.WaitAsync(Deadline));
        }
        finally
        {
            resume.Set();
        }
        EmbeddingResult[] results = await Task.WhenAll(first, second).WaitAsync(Deadline);
        Assert.All(results, result => Assert.Equal(3, result.TotalTokens));
        Assert.Equal(1, loads);
        Assert.Equal(4, model.Encodes);
    }

    [Fact]
    public async Task ReleaseDrainsTheWholeBatchAndTheNextRequestReloads()
    {
        using InferenceEngine engine = new("cpu");
        using ManualResetEventSlim resume = new();
        TaskCompletionSource encoding = new(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource releasing = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Probe first = new(() =>
        {
            encoding.TrySetResult();
            if (!resume.Wait(Deadline)) throw new TimeoutException();
        });
        Probe next = new();
        int loads = 0;
        using EmbeddingService service = new(engine, _ => ++loads == 1 ? first : next);
        Task<EmbeddingResult> active = Task.Run(() => service.GenerateAsync(Spec, Input));
        await encoding.Task.WaitAsync(Deadline);
        Task release = Task.Run(() =>
        {
            releasing.SetResult();
            service.Dispose();
        });
        try
        {
            await releasing.Task.WaitAsync(Deadline);
            Assert.False(release.IsCompleted);
            Assert.Equal(0, first.Disposals);
        }
        finally
        {
            resume.Set();
        }
        await Task.WhenAll(active, release).WaitAsync(Deadline);
        Assert.Equal(2, first.Encodes);
        Assert.Equal(1, first.Disposals);
        await service.GenerateAsync(Spec, Input).WaitAsync(Deadline);
        service.Dispose();
        Assert.Equal(2, loads);
        Assert.Equal(1, first.Disposals);
        Assert.Equal(1, next.Disposals);
    }

    [Fact]
    public async Task CancelledLoadIsDisposedAndNeverPublished()
    {
        using InferenceEngine engine = new("cpu");
        using CancellationTokenSource stop = new();
        Probe cancelled = new();
        Probe retry = new();
        using EmbeddingService service = new(engine, _ =>
        {
            if (stop.IsCancellationRequested) return retry;
            stop.Cancel();
            return cancelled;
        });
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => service.GenerateAsync(Spec, Input, stop.Token));
        Assert.Equal(1, cancelled.Disposals);
        Assert.Equal(0, cancelled.Encodes);
        await service.GenerateAsync(Spec, Input).WaitAsync(Deadline);
        Assert.Equal(2, retry.Encodes);
    }

    [Fact]
    public async Task OneFailedReleaseDoesNotStrandOtherWeightsOrKeepDisposedModelsCached()
    {
        using InferenceEngine engine = new("cpu");
        Probe broken = new(release: () => throw new IOException("injected"));
        Probe other = new();
        Probe replacement = new();
        Queue<Probe> loads = new([broken, other, replacement]);
        using EmbeddingService service = new(engine, _ => loads.Dequeue());
        await service.GenerateAsync(Spec, Input);
        await service.GenerateAsync(Spec with { LocalPath = "other.gguf" }, Input);
        AggregateException error = Assert.Throws<AggregateException>(service.Dispose);
        Assert.IsType<IOException>(Assert.Single(error.InnerExceptions));
        Assert.Equal(1, broken.Disposals);
        Assert.Equal(1, other.Disposals);
        await service.GenerateAsync(Spec, Input).WaitAsync(Deadline);
        Assert.Equal(2, replacement.Encodes);
    }

    [Fact]
    public async Task CancelledDeviceWaitAndFailedForwardReleaseBothGates()
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("embedding").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, SharedDevice>();
        using InferenceEngine engine = new(backend, "cuda:61247");
        int loads = 0;
        bool fail = true;
        using EmbeddingService service = new(engine, _ =>
        {
            loads++;
            return new Probe(() =>
            {
                bool acquired = DeviceGate.TryAcquireAll([backend], TimeSpan.Zero, out IDisposable slot);
                slot.Dispose();
                Assert.False(acquired);
                if (fail) throw new InvalidOperationException("injected");
            });
        });
        using (DeviceGate.Acquire(backend))
        {
            using CancellationTokenSource stop = new();
            Task pending = service.GenerateAsync(Spec, Input, stop.Token);
            Assert.False(pending.IsCompleted);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pending.WaitAsync(Deadline));
            Assert.Equal(0, loads);
        }
        await Assert.ThrowsAsync<InvalidOperationException>(() => service.GenerateAsync(Spec, Input).WaitAsync(Deadline));
        fail = false;
        await service.GenerateAsync(Spec, Input).WaitAsync(Deadline);
        Assert.Equal(1, loads);
        Assert.True(DeviceGate.TryAcquireAll([backend], TimeSpan.Zero, out IDisposable recovered));
        recovered.Dispose();
    }

    private sealed class Probe(Action? encode = null, Action? release = null) : EmbeddingService.IDecoder
    {
        public int Hidden => 1;
        internal int Encodes { get; private set; }
        internal int Disposals { get; private set; }

        public (float[] Vector, int Tokens) Encode(IBackend backend, string input)
        {
            encode?.Invoke();
            Assert.Equal(0, Disposals);
            Encodes++;
            return ([1f], input.Length);
        }

        public void Dispose()
        {
            Disposals++;
            release?.Invoke();
        }
    }

    public class SharedDevice : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(61247),
            "get_DeviceKey" => "cuda:61247",
            "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
