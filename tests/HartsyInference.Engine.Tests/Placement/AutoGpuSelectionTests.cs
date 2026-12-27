using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class AutoGpuSelectionTests
{
    private static TextPlacement Plan(string key, bool fits, TextPlacementMode mode = TextPlacementMode.Gpu) =>
        new(mode, fits, [key], 0, 100, fits ? 200 : 10, key);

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
