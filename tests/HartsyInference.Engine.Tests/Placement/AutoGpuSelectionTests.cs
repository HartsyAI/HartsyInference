using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class AutoGpuSelectionTests
{
    private static TextPlacement Plan(string key, bool fits, TextPlacementMode mode = TextPlacementMode.Gpu) =>
        new(mode, fits, [key], 0, 100, fits ? 200 : 10, key);

    [Fact]
    public void AutoSkipsIncompatiblePrimaryAndLargestSecondary()
    {
        GpuTopologyInfo[] devices =
        [
            new(0, "Pascal", 24L << 30, 23L << 30, 6, 1, 48),
            new(1, "Volta", 32L << 30, 31L << 30, 7, 0, 80),
            new(2, "Ampere", 12L << 30, 10L << 30, 8, 0, 60),
        ];
        (string key, TextPlacement plan) = TextService.SelectAutoGpu("cuda:0", [], () => ["cuda:1", "cuda:2"],
            candidate => TextPlacementProbe.UnsupportedPrimary(devices[BackendFactory.ParseOrdinal(candidate)], TextPlacementMode.Auto)
                ?? Plan(candidate, true));
        Assert.Equal("cuda:2", key);
        Assert.Equal(["cuda:0", "cuda:1", "cuda:2"], plan.AutoCandidates.Select(c => c.Primary));
        Assert.Equal([false, false, true], plan.AutoCandidates.Select(c => c.Feasible));
        Assert.Contains("SM 6.1", plan.AutoCandidates[0].Reason);
        Assert.Equal(100, plan.AutoCandidates[2].RequiredBytes);
        Assert.True(plan.Feasible);
        Assert.False(TextPlacementProbe.AllowsCudaStage(devices[1], required: false));
        NotSupportedException forced = Assert.Throws<NotSupportedException>(() =>
            TextPlacementProbe.AllowsCudaStage(devices[1], required: true));
        Assert.Contains("CUDA device 1 is SM 7.0", forced.Message);
        Assert.Contains("SM 7.5 or newer", forced.Message);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(7, 5)]
    [InlineData(8, 0)]
    public void UnknownOrSupportedCapabilityRemainsEligible(int major, int minor)
    {
        GpuTopologyInfo gpu = new(2, "device", 8L << 30, 7L << 30, major, minor, 40);
        Assert.Null(TextPlacementProbe.UnsupportedPrimary(gpu, TextPlacementMode.Auto));
        Assert.True(TextPlacementProbe.AllowsCudaStage(gpu, required: true));
        Assert.True(TextPlacementProbe.AllowsCudaStage(gpu, required: false));
    }

    [Fact]
    public void WarmSecondaryAvoidsReloadAndColdProbes()
    {
        List<string> probes = [];
        (string selected, _) = TextService.SelectAutoGpu("cuda:0", ["cuda:1"],
            () => throw new InvalidOperationException(), key =>
            {
                probes.Add(key);
                return Plan(key, true);
            });
        Assert.Equal("cuda:1", selected);
        Assert.Equal(["cuda:1"], probes);
    }

    [Fact]
    public void TighterRequestCanRejectBothWarmSlotsAndUseAnotherCard()
    {
        List<string> probes = [];
        (string selected, _) = TextService.SelectAutoGpu("cuda:0", ["cuda:0", "cuda:1"],
            () => ["cuda:1", "cuda:2", "cuda:0"], key =>
            {
                probes.Add(key);
                return Plan(key, key == "cuda:2");
            });
        Assert.Equal("cuda:2", selected);
        Assert.Equal(["cuda:0", "cuda:1", "cuda:2"], probes);
    }

    [Fact]
    public void KeepPrimaryDiagnosticWhenNoGpuFits()
    {
        (string selected, TextPlacement result) = TextService.SelectAutoGpu("cuda:0", ["cuda:2"],
            () => ["cuda:1"], key => Plan(key, false));
        Assert.Equal("cuda:0", selected);
        Assert.False(result.Feasible);
        Assert.Equal(selected, result.Reason);
        Assert.Equal(["cuda:2", "cuda:0", "cuda:1"], result.AutoCandidates.Select(c => c.Primary));
        Assert.All(result.AutoCandidates, c => Assert.False(c.Feasible));
    }

    [Fact]
    public void PreferResidentOverTransfersAndKeepWarmOnEquivalentCosts()
    {
        string Select(TextPlacementMode primary) => TextService.SelectAutoGpu("cuda:0", ["cuda:1"], () => [],
            key => Plan(key, true, key == "cuda:1" ? TextPlacementMode.Offload : primary)).Device;
        Assert.Equal("cuda:0", Select(TextPlacementMode.Gpu));
        Assert.Equal("cuda:1", Select(TextPlacementMode.Offload));
    }
}
