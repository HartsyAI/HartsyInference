using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

public sealed class MeshDeviceLeaseTests
{
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(10);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ConcurrentModelsOnOneBackendCannotCaptureOrMatteOnTheSameStream(bool allowIndependent)
    {
        using IDisposable settings = KnobProfileScope.Push(KnobProfile.Create("mesh").With(EngineKnobs.SameGpuConcurrent, allowIndependent));
        IBackend first = DispatchProxy.Create<IBackend, GraphDevice>();
        IBackend sibling = DispatchProxy.Create<IBackend, GraphDevice>();
        using IDisposable active = MeshDeviceLease.Acquire(first, default);
        bool acquired = DeviceGate.TryAcquireAll([sibling], TimeSpan.Zero, out IDisposable other);
        other.Dispose();
        Assert.Equal(allowIndependent, acquired);
        if (allowIndependent)
        {
            using CancellationTokenSource timeout = new(Deadline);
            using IDisposable independent = MeshDeviceLease.Acquire(sibling, timeout.Token);
        }
        await CancelWait(first);
        active.Dispose();
        using CancellationTokenSource deadline = new(Deadline);
        using IDisposable next = MeshDeviceLease.Acquire(first, deadline.Token);
    }

    [Fact]
    public async Task LeaseReleasesTheStreamIfWaitingForTheOrdinalIsCancelled()
    {
        using IDisposable settings = KnobProfileScope.Push(KnobProfile.Create("mesh").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, GraphDevice>();
        using (DeviceGate.Acquire(backend))
            await CancelWait(backend);
        using CancellationTokenSource deadline = new(Deadline);
        using IDisposable next = MeshDeviceLease.Acquire(backend, deadline.Token);
    }

    private static async Task CancelWait(IBackend backend)
    {
        using CancellationTokenSource stop = new(Deadline);
        TaskCompletionSource started = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Task waiting = Task.Run(() =>
        {
            started.SetResult();
            using IDisposable acquired = MeshDeviceLease.Acquire(backend, stop.Token);
        });
        await started.Task.WaitAsync(Deadline);
        await Task.Delay(50);
        Assert.False(waiting.IsCompleted);
        stop.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiting.WaitAsync(Deadline));
    }

    public class GraphDevice : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(61153),
            "get_StepGraphSupported" => true,
            "get_DeviceKey" => "cuda:61153",
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
