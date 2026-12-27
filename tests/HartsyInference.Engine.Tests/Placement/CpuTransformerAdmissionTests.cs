using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class CpuTransformerAdmissionTests
{
    private const long MiB = 1L << 20;
    private const long GiB = 1L << 30;
    private const long Row = 65536;
    private static readonly TransformerContext Work = new(16384, 16, 8192, Row, 1024, 8 * 1024);
    private static readonly CpuTransformerProfile Weights = new(GiB, 6 * GiB, 5 * GiB);
    private static readonly TextRequest Request = new() { Messages = [], RawTokenIds = new int[8], MaxTokens = 7 };

    [Fact]
    public void ColdCheckSeparatesMappingFromCommitAndConversionFromFixedCache()
    {
        const long commit = 6 * GiB + 512 * MiB;
        const long physical = commit + GiB;
        TextPlacement Plan(long? host, long? available) => CpuTransformerAdmission.Plan(Weights, Work, new MemoryPolicy(),
            host, available, 8, 7, "No free GPU memory.");
        TextPlacement fit = Plan(physical, commit);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(TextPlacementMode.Cpu, fit.Mode);
        Assert.Equal("conversion", fit.HostPeakPhase);
        Assert.Equal(physical, fit.RequiredBytes);
        Assert.Equal(commit, fit.CommitBytes);
        Assert.Contains("slower CPU", fit.Reason);
        Assert.Contains("1 B", Plan(physical - 1, commit).Reason);
        Assert.Contains("commit", Plan(physical, commit - 1).Reason);
        Assert.True(Plan(null, commit).TelemetryMissing);
        Assert.False(Plan(0, null).Feasible);
        Assert.False(Plan(0, null).TelemetryMissing);
    }

    [Fact]
    public void WarmCacheCountsResidentWeightsAndPrefixOnlyAgainstTheCap()
    {
        const long growth = 16 * Row + 8 * 1024;
        const long reserve = 512 * MiB;
        const long retained = 512 * MiB - growth;
        TextPlacement loaded = CpuTransformerAdmission.Plan(Weights, Work, new MemoryPolicy(), 8 * GiB, 7 * GiB, 8, 7, null);
        MemoryPolicy policy = new() { RamLimit = "7GiB" };
        TextRequest request = Request with { Memory = policy };
        TextService.ValidateReuse(loaded, policy, request);
        TextPlacement Run(long existing, long? host, long? commit) => CpuTransformerAdmission.Forecast(
            loaded, request, 8, 0, host, commit, existing, false);
        TextPlacement fit = Run(retained, growth + reserve, growth);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(growth + reserve, fit.RequiredBytes);
        Assert.Equal(growth, fit.CommitBytes);
        Assert.Equal(16, fit.ContextTokens);
        Assert.False(Run(retained + 1, 2 * GiB, 2 * GiB).Feasible);
        Assert.False(Run(retained, growth + reserve - 1, growth).Feasible);
        Assert.False(Run(retained, growth + reserve, growth - 1).Feasible);
    }

    [Fact]
    public void UnknownCpuLoaderDoesNotAcceptAnUncheckedCapOrForcedPlacement()
    {
        CpuTransformerAdmission.Validate(new MemoryPolicy(), TextPlacementMode.Auto, false);
        Assert.Throws<NotSupportedException>(() => CpuTransformerAdmission.Validate(
            new MemoryPolicy { RamLimit = "1GiB" }, TextPlacementMode.Auto, false));
        Assert.Throws<NotSupportedException>(() => CpuTransformerAdmission.Validate(
            new MemoryPolicy { RamReserve = "32MiB" }, TextPlacementMode.Auto, false));
        foreach (TextPlacementMode mode in new[] { TextPlacementMode.Gpu, TextPlacementMode.Split, TextPlacementMode.Offload })
            Assert.Throws<NotSupportedException>(() => CpuTransformerAdmission.Validate(new MemoryPolicy(), mode, true));
    }

    [Fact]
    public void AutoWithoutAnAllowedGpuHonorsFallbackPermissionEvenWhenTheEngineStartsOnCpu()
    {
        MemoryPolicy policy = new() { CpuFallback = "off" };
        Assert.Throws<ArgumentException>(() => TextService.ValidateCpuSelection(null, "auto", "cpu", policy));
        Assert.Throws<ArgumentException>(() => TextService.ValidateCpuSelection("auto", "cpu", "cpu", policy));
        TextService.ValidateCpuSelection(null, "cpu", "cpu", policy);
        TextService.ValidateCpuSelection("cpu", "auto", "cpu", policy);
        Assert.Throws<ArgumentException>(() => TextService.ValidateCpuSelection("cpu", "auto", "cpu", policy with { CpuCompute = "off" }));
    }
}
