using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Services;
using HostBackend = HartsyInference.Engine.Tests.Placement.SingleDeviceTextRoutingTests.HostBackend;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class TextIdleReleaseTests
{
    private static TextDeviceSlot Loaded(InferenceEngine engine, string device, string path)
    {
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot(device);
        slot.LoadedPath = path;
        return slot;
    }

    [Fact]
    public void ZeroAvailableIsPressureButUnknownDisabledOrSufficientKeepsTheModel()
    {
        using InferenceEngine engine = new("cpu");
        TextDeviceSlot slot = Loaded(engine, "cpu", "local.gguf");
        engine.HostMemoryProbe = () => throw new InvalidOperationException();
        Assert.Equal(0, engine.Text.ReleaseIdleModels(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.Text.ReleaseIdleModels(-1));
        engine.HostMemoryProbe = () => default;
        Assert.Equal(0, engine.Text.ReleaseIdleModels(1024));
        engine.HostMemoryProbe = () => new(2048, 1024, 0);
        Assert.Equal(0, engine.Text.ReleaseIdleModels(1024));
        Assert.Equal("local.gguf", slot.LoadedPath);
        engine.HostMemoryProbe = () => new(2048, 0, 2048);
        Assert.Equal(1, engine.Text.ReleaseIdleModels(1024));
        Assert.Null(slot.LoadedPath);
        Assert.Equal(0, engine.Text.ReleaseIdleModels(1024));
        Assert.Same(slot, ((TextService)engine.Text).EnsureSlot("cpu"));
    }

    [Fact]
    public async Task PreservesRequestedPathLockedSlotAndLeaseIncludingQueuedWork()
    {
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => new(4096, 0, null) };
        TextDeviceSlot slot = Loaded(engine, "cpu", "warm.gguf");
        Assert.Equal(0, engine.Text.ReleaseIdleModels(2048, Path.GetFullPath("warm.gguf")));
        await slot.Lock.WaitAsync();
        try
        {
            Assert.Equal(0, engine.Text.ReleaseIdleModels(2048));
            slot.EnterLease();
        }
        finally { slot.Lock.Release(); }
        try
        {
            Assert.Equal(0, engine.Text.ReleaseIdleModels(2048));
            await engine.Text.TrimMemoryPool();
            Assert.True(slot.HasLeases);
            Assert.Equal("warm.gguf", slot.LoadedPath);
        }
        finally { slot.ExitLease(); }
        Assert.Equal(1, engine.Text.ReleaseIdleModels(2048, "other.gguf"));
    }

    [Theory]
    [InlineData(null, 1)]
    [InlineData(1024L, 1)]
    [InlineData(1023L, 2)]
    public void MeasuresAgainOutsideLocksAndStopsAsSoonAsTheThresholdIsMet(long? afterFirst, int expected)
    {
        using InferenceEngine engine = new("cpu");
        TextDeviceSlot first = Loaded(engine, "cpu", "cpu.gguf");
        TextDeviceSlot next = Loaded(engine, "cuda:38176", "gpu.gguf");
        int probes = 0;
        engine.HostMemoryProbe = () =>
        {
            if (++probes == 1) return new(2048, 0, null);
            Assert.Equal(1, first.Lock.CurrentCount);
            Assert.Null(first.LoadedPath);
            Assert.Equal(0, engine.Text.ReleaseIdleModels(1024));
            return new(2048, afterFirst, null);
        };
        Assert.Equal(expected, engine.Text.ReleaseIdleModels(1024));
        Assert.Equal(expected == 1, next.LoadedPath is not null);
        Assert.Equal(expected * 2, probes);
    }

    [Fact]
    public void OccupiedSecondaryGateOrCancellationLeavesAllStagesUsable()
    {
        using IDisposable settings = KnobProfile.Create("idle-release").With(EngineKnobs.SameGpuConcurrent, false).Push();
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => new(2048, 0, null) };
        TextDeviceSlot slot = Loaded(engine, "cuda:38179", "split.gguf");
        IBackend primary = DispatchProxy.Create<IBackend, HostBackend>();
        IBackend extra = DispatchProxy.Create<IBackend, HostBackend>();
        ((HostBackend)primary).Device = DeviceKind.Cuda(38179);
        ((HostBackend)extra).Device = DeviceKind.Vulkan(38180);
        slot.Backend = primary;
        slot.ExtraStageBackends = [extra];
        using (DeviceGate.AcquireForCudaOrdinal(38180))
        {
            Assert.Equal(0, engine.Text.ReleaseIdleModels(1024));
            Assert.True(DeviceGate.TryAcquireAll([primary], TimeSpan.Zero, out IDisposable held));
            held.Dispose();
        }
        using CancellationTokenSource source = new();
        ((HostBackend)extra).OnDeviceRead = source.Cancel;
        Assert.Throws<OperationCanceledException>(() => engine.Text.ReleaseIdleModels(1024, cancel: source.Token));
        Assert.Equal("split.gguf", slot.LoadedPath);
        Assert.False(((HostBackend)primary).Disposed);
        Assert.False(((HostBackend)extra).Disposed);
        ((HostBackend)extra).OnDeviceRead = null;
        Assert.Equal(1, engine.Text.ReleaseIdleModels(1024));
        Assert.True(((HostBackend)primary).Disposed);
        Assert.True(((HostBackend)extra).Disposed);
        Assert.Null(slot.Backend);
        Assert.Null(slot.ExtraStageBackends);
    }
}
