using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Checks the server policy on the SystemOne entry point without loading weights or opening a GPU.</summary>
public sealed class DecisionPolicyTests
{
    private static ModelSpec Spec => new() { Requested = "decision", Modality = Modality.Decision, LocalPath = AppContext.BaseDirectory };

    private sealed class Pipeline(Action release, Exception? failure = null) : IDecisionPipeline
    {
        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default) =>
            failure is null ? "ok" : throw failure;

        public void Dispose() => release();
    }

    [Theory]
    [InlineData("ram")]
    [InlineData("mapped")]
    [InlineData("split")]
    [InlineData("offload")]
    public async Task UnsupportedPolicyNeverOpensTheCheckpoint(string setting)
    {
        MemoryPolicy memory = setting switch
        {
            "ram" => new() { RamLimit = "1" },
            "mapped" => new() { StorageOffload = "off" },
            _ => new() { Mode = setting },
        };
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = memory });
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) => throw new InvalidOperationException("unexpected load");
        await Assert.ThrowsAsync<NotSupportedException>(() => service.DecideAsync(Spec, "{}"));
    }

    [Theory]
    [InlineData("keep", 1, 0)]
    [InlineData("unload", 2, 2)]
    public async Task CpuDecisionsObserveRetentionAndIgnoreGpuOnlyLimits(string retention, int expectedLoads, int expectedReleases)
    {
        int loads = 0, releases = 0;
        using InferenceEngine engine = new("cpu", new EngineOptions
        {
            Memory = new() { Retention = retention, CpuOffload = "off", VramLimit = "0", MultiGpu = "off" },
        });
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) =>
        {
            loads++;
            return new Pipeline(() => releases++);
        };
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}"));
        Assert.Equal("ok", await service.DecideAsync(Spec, "{}"));
        Assert.Equal(expectedLoads, loads);
        Assert.Equal(expectedReleases, releases);
    }

    [Fact]
    public async Task TransientDecisionPreservesTheOriginalFailureDuringCleanup()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { Retention = "unload" } });
        DecisionService service = (DecisionService)engine.Decisions;
        OperationCanceledException failure = new();
        bool released = false;
        service.Opener = (_, _) => new Pipeline(() =>
        {
            released = true;
            throw new InvalidOperationException("release failed");
        }, failure);
        Assert.Same(failure, await Assert.ThrowsAsync<OperationCanceledException>(() => service.DecideAsync(Spec, "{}")));
        Assert.True(released);
    }

    [Fact]
    public void CudaClefRequiresHostAndStoragePermissionsAndRejectsUnverifiedDeviceLimits()
    {
        foreach (MemoryPolicy policy in new MemoryPolicy[]
        {
            new() { CpuCompute = "off" }, new() { CpuOffload = "off" }, new() { StorageOffload = "off" },
            new() { VramLimit = "16GiB" }, new() { VramReserve = "1GiB" }, new() { Mode = "gpu" },
        })
            Assert.Throws<NotSupportedException>(() => DecisionService.ValidateMemory(policy, DeviceKind.Cuda(1), gguf: true));

        DecisionService.ValidateMemory(new() { Mode = "offload", MultiGpu = "off" }, DeviceKind.Cuda(1), gguf: true);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADeviceTrunkStillNeedsCpuComputationForTheDecisionHead(bool gguf)
    {
        foreach (DeviceKind device in new[] { DeviceKind.Cuda(1), DeviceKind.Vulkan(2) })
        {
            NotSupportedException failure = Assert.Throws<NotSupportedException>(() =>
                DecisionService.ValidateMemory(new() { CpuCompute = "off" }, device, gguf));
            Assert.Contains("cpuCompute", failure.Message);
            DecisionService.ValidateMemory(new() { CpuCompute = "on" }, device, gguf);
        }
    }

    [Fact]
    public void APreloadDoesNotGuaranteeResidentDirectoryWeights()
    {
        foreach (MemoryPolicy policy in new MemoryPolicy[]
        {
            new() { Mode = "gpu" }, new() { CpuOffload = "off" }, new() { StorageOffload = "off" },
        })
            Assert.Throws<NotSupportedException>(() => DecisionService.ValidateMemory(policy, DeviceKind.Cuda(1), gguf: false));
        DecisionService.ValidateMemory(new(), DeviceKind.Cuda(1), gguf: false);
    }

    [Fact]
    public void TransientGpuPreloadsAreIsolatedUnlessTheLoaderAlreadyOwnsItsBackend()
    {
        Assert.True(DecisionService.IsolateTransient(DeviceKind.Cuda(1), gguf: false));
        Assert.True(DecisionService.IsolateTransient(DeviceKind.Vulkan(2), gguf: false));
        Assert.True(DecisionService.IsolateTransient(DeviceKind.Vulkan(2), gguf: true));
        Assert.False(DecisionService.IsolateTransient(DeviceKind.Cuda(1), gguf: true));
        Assert.False(DecisionService.IsolateTransient(DeviceKind.Cpu, gguf: true));
        Assert.False(DecisionService.IsolateTransient(DeviceKind.Cpu, gguf: false));
    }

    [Fact]
    public void ExpertCacheNeverExceedsTheServerCeiling()
    {
        const long available = 3L << 30;
        Assert.Equal(available, DecisionService.ExpertBudget(available, -1, null));
        Assert.Equal(300L << 20, DecisionService.ExpertBudget(available, -1, new() { ExpertCacheVram = "300MiB" }));
        Assert.Equal(1L, DecisionService.ExpertBudget(available, -1, new() { ExpertCacheVram = "0" }));
    }
}
