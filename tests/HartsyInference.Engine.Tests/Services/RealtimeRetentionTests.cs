using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

public sealed class RealtimeRetentionTests
{
    private sealed class Session(Task stopped) : IAsyncDisposable
    {
        public ValueTask DisposeAsync() => new(stopped);
    }

    [Theory]
    [InlineData("unload", null)]
    [InlineData("keep", "live")]
    [InlineData(null, "live")]
    public async Task ServerRetentionAppliesOnlyAfterTheLoopStops(string? retention, string? expectedPath)
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new MemoryPolicy { Retention = retention } });
        TextService service = (TextService)engine.Text;
        TextRequest load = service.ResolveAuto(null, new TextRequest { Messages = [], Device = "cpu" }, preview: false);
        TextDeviceSlot slot = new() { LoadedPath = "live" };
        await slot.Lock.WaitAsync();
        TaskCompletionSource stopped = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Task closing = service.CloseRealtimeAsync(slot, new Session(stopped.Task), load, []).AsTask();
        Assert.False(closing.IsCompleted);
        Assert.Equal(0, slot.Lock.CurrentCount);
        Assert.Equal("live", slot.LoadedPath);
        stopped.SetResult();
        await closing;
        Assert.Equal(expectedPath, slot.LoadedPath);
        Assert.Equal(1, slot.Lock.CurrentCount);
    }

    [Theory]
    [InlineData(true, null)]
    [InlineData(false, "live")]
    public async Task CancelledStartCanOnlyUnloadTheAcquiredRuntime(bool acquired, string? expectedPath)
    {
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        TextDeviceSlot slot = new() { LoadedPath = "live" };
        await slot.Lock.WaitAsync();
        TextRequest load = new() { Messages = [], AlwaysFreeMemory = true };
        await service.CloseRealtimeAsync(slot, null, load, acquired ? [] : null);
        Assert.Equal(expectedPath, slot.LoadedPath);
        Assert.Equal(1, slot.Lock.CurrentCount);
    }

    [Fact]
    public async Task FailedStopReleasesSlotWithoutUnloadingAnUnconfirmedLoop()
    {
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        TextDeviceSlot slot = new() { LoadedPath = "live" };
        await slot.Lock.WaitAsync();
        InvalidOperationException failure = new("stop");
        Session session = new(Task.FromException(failure));
        TextRequest load = new() { Messages = [], AlwaysFreeMemory = true };
        Assert.Same(failure, await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.CloseRealtimeAsync(slot, session, load, []).AsTask()));
        Assert.Equal("live", slot.LoadedPath);
        Assert.Equal(1, slot.Lock.CurrentCount);
    }

    [Fact]
    public async Task RefusedUnloadPreservesLeasesAndReleasesBothGateAndSlot()
    {
        const int ordinal = 48973;
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        TextDeviceSlot slot = new() { LoadedPath = "live" };
        await slot.Lock.WaitAsync();
        slot.EnterLease();
        try
        {
            TextRequest load = new() { Messages = [], AlwaysFreeMemory = true };
            await Assert.ThrowsAsync<HartsyInferenceException>(() =>
                service.CloseRealtimeAsync(slot, null, load, [ordinal]).AsTask());
            Assert.True(slot.HasLeases);
            Assert.Equal("live", slot.LoadedPath);
            Assert.Equal(1, slot.Lock.CurrentCount);
            using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(2));
            using IDisposable gate = DeviceGate.AcquireForCudaOrdinal(ordinal, timeout.Token);
        }
        finally
        {
            slot.ExitLease();
        }
    }
}
