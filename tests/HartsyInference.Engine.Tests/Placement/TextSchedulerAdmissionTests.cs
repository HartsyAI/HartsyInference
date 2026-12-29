using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Scheduling eligibility is evaluated after resolving both server and request policies on cold and warm calls.</summary>
public sealed class TextSchedulerAdmissionTests
{
    private static TextRequest Ordinary => new() { Messages = [], RawTokenIds = [1, 2], MaxTokens = 8 };

    [Fact]
    public void UnconstrainedAutoAndDevicePreferencesRemainEligibleForBatching()
    {
        Assert.True(TextService.ScheduledRouteAllowed(Ordinary, false));
        MemoryPolicy policy = new() { Mode = "auto", Devices = ["cuda:0"], VramLimit = "auto", Retention = "keep" };
        TextRequest resolved = TextService.ResolveMemory(Ordinary, policy, "cuda:0");
        Assert.True(TextService.ScheduledRouteAllowed(resolved, false));
    }

    [Fact]
    public void GpuAllowlistLeavesAnExplicitCpuEngineOnCpu()
    {
        MemoryPolicy policy = new() { Devices = ["cuda:1"] };
        Assert.Equal("cpu", TextService.ResolveMemory(Ordinary, policy, "cpu").Device);
        Assert.Equal("cuda:1", TextService.ResolveMemory(Ordinary, policy, "cuda").Device);
        Assert.Throws<ArgumentException>(() => TextService.ResolveMemory(Ordinary, policy, "cuda:0"));
        Assert.Throws<ArgumentException>(() => TextService.ResolveMemory(Ordinary, policy with { CpuCompute = "off" }, "cpu"));
    }

    [Fact]
    public void EveryResolvedBudgetUsesThePipelineForBothColdAndLongerWarmRequests()
    {
        MemoryPolicy[] budgets =
        [
            new() { VramLimit = "8GiB" }, new() { RamLimit = "16GiB" },
            new() { VramReserve = "2GiB" }, new() { RamReserve = "512MiB" },
            new() { PinnedRamLimit = "0" }, new() { ExpertCacheVram = "1GiB" }, new() { ExpertCacheRam = "0" },
        ];
        foreach (MemoryPolicy budget in budgets)
        {
            TextRequest cold = TextService.ResolveMemory(Ordinary with { Memory = budget }, null, "cuda:0");
            TextRequest warm = TextService.ResolveMemory(Ordinary with { MaxTokens = 16384, Memory = new() }, budget, "cuda:0");
            Assert.False(TextService.ScheduledRouteAllowed(cold, false));
            Assert.False(TextService.ScheduledRouteAllowed(warm, false));
        }
    }

    [Fact]
    public async Task CancellingAReplacementReleasesTheSlotWhileTheOriginalLeaseIsStillActive()
    {
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        TextDeviceSlot slot = service.EnsureSlot("cpu");
        slot.LoadedPath = "serving.gguf";
        slot.EnterLease();
        try
        {
            using CancellationTokenSource cancel = new();
            DeploymentRequest request = new()
            {
                DeploymentId = "replacement",
                Device = "cpu",
                Model = new ModelSpec { Requested = "other", LocalPath = "other.gguf", Modality = Modality.Text },
            };
            Task<DeploymentStatus> replacement = service.DeployAsync(request, cancel.Token);
            Assert.Equal(0, slot.Lock.CurrentCount);
            cancel.CancelAfter(TimeSpan.FromMilliseconds(100));
            OperationCanceledException error = await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                replacement.WaitAsync(TimeSpan.FromSeconds(10)));
            Assert.Equal(cancel.Token, error.CancellationToken);
            Assert.Equal(1, slot.Lock.CurrentCount);
            Assert.True(slot.HasLeases);
            Assert.Equal("serving.gguf", slot.LoadedPath);
        }
        finally
        {
            slot.ExitLease();
        }
    }

    [Fact]
    public void FreeMemoryKeepsTheServingSlotUntilItsLeaseDrainsAndReusesTheLockAfterRelease()
    {
        using InferenceEngine engine = new("cpu");
        TextService text = (TextService)engine.Text;
        text.UnloadLeaseWait = TimeSpan.Zero;
        TextDeviceSlot slot = text.EnsureSlot("cpu");
        CpuBackend backend = new();
        slot.Backend = backend;
        slot.LoadedPath = "busy.gguf";
        slot.PlannedPlacement = new(TextPlacementMode.Cpu, true, ["cpu"], 0, 0, 0, "loaded");
        slot.EnterLease();
        try
        {
            engine.FreeMemory();
            Assert.Same(slot, text.EnsureSlot("cpu"));
            Assert.True(slot.HasLeases);
            Assert.Same(backend, slot.Backend);
            Assert.Equal("busy.gguf", Assert.Single(text.LoadedPlacements).ModelPath);
        }
        finally
        {
            slot.ExitLease();
        }

        engine.FreeMemory();
        Assert.Same(slot, text.EnsureSlot("cpu"));
        Assert.Null(slot.Backend);
        Assert.Null(slot.LoadedPath);
        Assert.Empty(text.LoadedPlacements);
    }

    [Fact]
    public void WarmBudgetedPreviewLeavesAnActiveSchedulersLeaseIntact()
    {
        using InferenceEngine engine = new("cpu");
        TextService text = (TextService)engine.Text;
        TextDeviceSlot slot = text.EnsureSlot("cpu");
        TextPlacement placement = new(TextPlacementMode.Cpu, true, ["cpu"], 0, 0, 0, "loaded")
        {
            Transformer = new TransformerContext(32768, 4, 8192, 256, 512, 1024),
        };
        slot.PlannedPlacement = placement;
        slot.EnterLease();
        try
        {
            TextRequest request = Ordinary with { Memory = new MemoryPolicy { RamLimit = "8GiB" } };
            TextPlacement preview = text.PreviewLoaded(new LoadedModelPlacement("cpu", "test.gguf", placement), request);
            Assert.False(preview.Feasible);
            Assert.True(preview.TelemetryMissing);
            Assert.Contains("busy", preview.Reason);
            Assert.False(slot.WaitForLeases(TimeSpan.Zero));
            Assert.Same(placement, slot.PlannedPlacement);
        }
        finally
        {
            slot.ExitLease();
        }
        Assert.True(slot.WaitForLeases(TimeSpan.Zero));
    }
}
