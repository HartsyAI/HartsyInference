using HartsyInference.Core.Exceptions;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class OptionalCudaCandidateTests
{
    private static GpuTopologyInfo? Probe(int ordinal) => ordinal switch
    {
        1 => null,
        2 => new GpuTopologyInfo(2, "Pascal", 8L << 30, 6L << 30, 6, 1, 20),
        _ => new GpuTopologyInfo(ordinal, "Ampere", 8L << 30, 6L << 30, 8, 0, 40),
    };

    [Fact]
    public void MixedAllowlistProbesOnlyCudaSiblingsAndPreservesSupportedOrder()
    {
        MemoryPolicy policy = MemoryPolicy.Resolve(null, new MemoryPolicy
        {
            Devices = ["cuda:0", "vulkan:0", "cuda:4", "cuda:1", "cuda:2", "cuda:3"],
        });
        List<int> probes = [];
        GpuTopologyInfo[] stages = TextPlacementProbe.AllowedCudaStages(policy, "cuda:0", false, ordinal =>
        {
            probes.Add(ordinal);
            return Probe(ordinal);
        }).ToArray();
        Assert.Equal([4, 1, 2, 3], probes);
        Assert.Equal([4, 3], stages.Select(gpu => gpu.Ordinal));
    }

    [Fact]
    public void MixedAllowlistCanLeaveNoCudaSiblings()
    {
        MemoryPolicy policy = new() { Devices = ["cuda:0", "vulkan:0", "cuda:1", "cuda:2"] };
        Assert.Empty(TextPlacementProbe.AllowedCudaStages(policy, "cuda:0", false, Probe));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ForcedRanksAndRatiosMustKeepEveryDevice(bool ratios)
    {
        GpuTopologyInfo[] Stages(string key)
        {
            MemoryPolicy policy = MemoryPolicy.Resolve(null, new MemoryPolicy
            {
                Devices = ["cuda:0", key, "cuda:3"],
                SplitRatios = ratios ? [1, 2, 1] : null,
            });
            return TextPlacementProbe.AllowedCudaStages(policy, "cuda:0", !ratios, Probe).ToArray();
        }

        Assert.Contains("CUDA devices", Assert.Throws<NotSupportedException>(() => Stages("vulkan:0")).Message);
        Assert.Contains("cuda:1 is unavailable", Assert.Throws<ArgumentException>(() => Stages("cuda:1")).Message);
        Assert.Contains("SM 6.1", Assert.Throws<NotSupportedException>(() => Stages("cuda:2")).Message);
        Assert.Equal([4, 3], Stages("cuda:4").Select(gpu => gpu.Ordinal));
    }

    [Theory]
    [InlineData("cuda:0", "cuda:1", TextPlacementMode.Offload)]
    [InlineData("cuda:1", "cuda:0", TextPlacementMode.Gpu)]
    public void ProbeFailureCannotEraseAnExecutableAlternative(string primary, string sibling, TextPlacementMode alternative)
    {
        (string selected, TextPlacement best) = TextService.SelectAutoGpu(primary, [], () => [sibling],
            key => key == "cuda:1"
                ? TextPlacementProbe.UnavailablePrimary(key, TextPlacementMode.Auto, true, "Probe failed.")
                : new TextPlacement(alternative, true, [key], 0, 100, 200, "Fits."));
        Assert.Equal("cuda:0", selected);
        Assert.Equal(alternative, best.Mode);
        Assert.True(best.Feasible);
        TextPlacementCandidate failed = Assert.Single(best.AutoCandidates, candidate => !candidate.Feasible);
        Assert.True(failed.TelemetryMissing);
        Assert.Contains("cuda:1", failed.Reason);
        Assert.Contains("Probe failed.", failed.Reason);
    }

    [Theory]
    [InlineData(TextPlacementMode.Auto, false)]
    [InlineData(TextPlacementMode.Gpu, true)]
    [InlineData(TextPlacementMode.Split, true)]
    [InlineData(TextPlacementMode.Offload, true)]
    public void SelectedPrimaryOrForcedModeStillFails(TextPlacementMode mode, bool candidate)
    {
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() =>
            TextPlacementProbe.UnavailablePrimary("cuda:1", mode, candidate, null));
        Assert.Contains("CUDA device 'cuda:1' was not found", error.Message);
    }
}
