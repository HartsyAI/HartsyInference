using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>PixVid's world model against the unchanged upstream code (Roblox/PixVid, commit 478cfe80): a random two-layer model under the released key
/// names and dtypes, through upstream's own rollout of ten frames, twice as long as its window, with a turning and moving camera. F32 on the CPU on
/// both sides. Regenerate with <c>tests/python-reference/pixvid/dump_pixvid_world.py</c>.</summary>
public sealed class PixVidWorldParityTests(ITestOutputHelper output)
{
    private const double Tolerance = 2e-5;

    [Theory]
    [InlineData("clean", true)]
    [InlineData("clean", false)]
    [InlineData("noisy", true)]
    [InlineData("noisy", false)]
    public void EveryCallOfARolloutMatchesUpstream(string rollout, bool stages)
    {
        using CpuBackend backend = new();
        using PixVidWorldReference reference = new();

        Dictionary<string, double> errors = reference.Replay(backend, rollout, stages);

        foreach ((string stage, double error) in errors) output.WriteLine($"{stage}: {error:E2}");
        Assert.All(errors, entry => Assert.True(entry.Value <= Tolerance, $"{entry.Key}: {entry.Value:E3} exceeds {Tolerance:E0}"));
    }

    /// <summary>The released model computes in BF16, so a window that stores BF16 loses no more than upstream does.</summary>
    [Fact]
    public void ABf16WindowStaysClose()
    {
        using CpuBackend backend = new();
        using PixVidWorldReference reference = new();

        Dictionary<string, double> errors = reference.Replay(backend, "clean", stages: false, DType.BF16);

        output.WriteLine($"v: {errors["v"]:E2}");
        Assert.InRange(errors["v"], 0, 1e-2);
    }
}
