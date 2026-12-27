using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Load retries and slot reuse must honor the limits of the request that will execute.</summary>
public sealed class TextPlacementReuseTests
{
    private const long GiB = 1L << 30;
    private static TextRequest Request => new() { Messages = [], Placement = "auto", Device = "cuda:0" };
    private static TextPlacement Split => new(TextPlacementMode.Split, true, ["cuda:0", "cuda:1"], 0, 5 * GiB, 8 * GiB, "split");

    [Fact]
    public void ResidentOomReplansAnOffloadUnderTheSameCapsAndCannotBeReusedAsGpu()
    {
        MemoryPolicy policy = MemoryPolicy.Resolve(null, new()
        {
            Devices = ["cuda:0"], ExpertCacheVram = "512MiB", PinnedRamLimit = "0", VramLimit = "8GiB",
        });
        Exception error = new InvalidOperationException("upload", new OutOfVramException("allocation"));
        TextRequest retry = Assert.IsType<TextRequest>(TextService.Qwen4OffloadRetry(Request, policy, error));
        Assert.Equal("offload", retry.Placement);
        Assert.Equal("cuda:0", retry.Device);
        Assert.Same(policy, retry.Memory);
        Assert.Equal(0L, retry.Memory!.PinnedRamLimitBytes);
        TextPlacement forecast = TextPlacementProbe.PlanSnapshot(new(GiB, 4 * GiB, 4, 0, 8192), null,
            [new("cuda:0", 16 * GiB)], TextPlacementModes.Parse(retry.Placement), policy, 12 * GiB, null, 12);
        Assert.True(forecast.Feasible, forecast.Reason);
        Assert.Equal(TextPlacementMode.Offload, forecast.Mode);
        Assert.Equal(GiB / 2, forecast.ExpertBudgetBytes);
        TextPlacement loaded = forecast with { ExpertHostBudgetBytes = 0, AdmissionPolicy = policy };
        TextService.ValidateReuse(loaded, policy, Request);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy, Request with { Placement = "gpu" }));
        Assert.Null(TextService.Qwen4OffloadRetry(retry, policy, error));
    }

    [Fact]
    public void ResidentRetryRequiresAnAutomaticPlacementAndOnlyRecoverableVramFailures()
    {
        OutOfVramException oom = new("upload");
        Assert.Null(TextService.Qwen4OffloadRetry(Request with { Placement = "gpu" }, new(), oom));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new() { Mode = "gpu" }, oom));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new() { AllowFallback = false }, oom));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new() { CpuCompute = "off" }, oom));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new() { CpuOffload = "off" }, oom));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new() { StorageOffload = "off" }, oom));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new(), new InvalidDataException("bad weights", oom)));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new(), new AggregateException(oom, new OperationCanceledException())));
        Assert.Null(TextService.Qwen4OffloadRetry(Request, new(), new OutOfVramException("terminal") { RetryCannotHelp = true }));
    }

    [Fact]
    public void WarmSplitWithCpuMissesCannotBypassOffloadOrCopyLimits()
    {
        TextPlacement loaded = Split with { CpuExperts = true, StorageBacked = true, ExpertBudgetBytes = GiB };
        TextService.ValidateReuse(loaded, new(), Request);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, new() { CpuOffload = "off" }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, new() { CpuCompute = "off" }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, new() { PinnedRamLimit = "0" }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, new() { ExpertCacheRam = "1GiB" }, Request));
        TextService.ValidateReuse(Split, new() { CpuOffload = "off", PinnedRamLimit = "0" }, Request);
    }

    [Theory]
    [InlineData("tensor")]
    [InlineData("expert")]
    [InlineData("component")]
    public void WarmSplitDoesNotMasqueradeAsAnotherExecutor(string kind) =>
        Assert.Throws<NotSupportedException>(() => TextService.ValidateReuse(Split, new() { SplitMode = kind }, Request));

    [Fact]
    public void OnlyEquivalentLayerRatiosInTheSameDeviceOrderCanReuseASplit()
    {
        MemoryPolicy applied = MemoryPolicy.Resolve(null, new() { Devices = ["cuda:0", "cuda:1"], SplitRatios = [1, 3] });
        TextPlacement loaded = Split with { AdmissionPolicy = applied };
        TextService.ValidateReuse(loaded, applied with { SplitRatios = [2, 6] }, Request);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, applied with { SplitRatios = [1, 1] }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, applied with { Devices = ["cuda:1", "cuda:0"] }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(Split, applied, Request));
    }

    [Fact]
    public void StaticWarmPlacementCannotPromiseAdditionalHeadroomOrIgnoreItUnderALowerLimit()
    {
        MemoryPolicy policy = new() { VramReserve = "2GiB", RamReserve = "1GiB", VramLimit = "6GiB" };
        TextPlacement loaded = Split with { AdmissionPolicy = policy };
        TextService.ValidateReuse(loaded, policy, Request);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy with { RamReserve = "2GiB" }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy with { VramReserve = "3GiB" }, Request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, policy with { VramLimit = "5GiB" }, Request));
    }
}
