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

    [Theory]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    public void ShortPromptNeedsHiddenAndVocabularyRowsBeforeAndAfterLoad(string architecture)
    {
        const int hidden = 4096, vocabulary = 151936;
        CpuTransformerProfile weights = new(GiB, 2 * GiB, 2 * GiB)
        {
            Architecture = architecture, VocabSize = vocabulary, HiddenSize = hidden,
        };
        TextRequest request = Request with
        {
            RawTokenIds = [7], MaxTokens = 1, Temperature = 0, TopK = 0, TopP = 1, MinP = 0, RepetitionPenalty = 1,
            Memory = new() { RamReserve = "0" },
        };
        TransformerContext work = Work with { PlannedRows = 3, PlannedPrefill = 1024 };
        const long logits = (hidden + vocabulary) * sizeof(float);
        const long incremental = 3 * Row + logits + sizeof(int);
        const long commit = 2 * GiB + incremental;
        TextPlacement Cold(long available) => CpuTransformerAdmission.Plan(weights, work, request.Memory,
            GiB + commit, available, 1, 1, null, request: request);
        TextPlacement loaded = Cold(commit);
        Assert.True(loaded.Feasible, loaded.Reason);
        Assert.Equal(commit, loaded.CommitBytes);
        Assert.Equal(GiB + commit, loaded.HostRequiredBytes);
        Assert.Equal("logits and sampling", loaded.HostPeakPhase);
        Assert.Contains("Free 1 B", Cold(commit - 1).Reason);
        TextPlacement Warm(TextRequest next, long available) =>
            CpuTransformerAdmission.Forecast(loaded, next, 1, 0, GiB, available, 0, false);
        Assert.True(Warm(request, incremental).Feasible);
        Assert.Contains("Free 1 B", Warm(request, incremental - 1).Reason);
        TextRequest speculative = request with { SpeculativeDecode = true, MaxTokens = 10 };
        Assert.Equal(12 * Row + 9 * logits + 10 * sizeof(int), Warm(speculative, GiB).CommitBytes);
        Assert.Equal(5 * Row + 3 * logits + 3 * sizeof(int), Warm(speculative with { MaxTokens = 3 }, GiB).CommitBytes);
        TextRequest scored = request with { ReturnTokenScores = true };
        Assert.Equal(incremental + vocabulary * sizeof(float) + 2 * 16, Warm(scored, GiB).CommitBytes);
        TextRequest filtered = scored with
        {
            Temperature = 0.7, TopK = 42, TopP = 0.9, MinP = 0.1, RepetitionPenalty = 1.1, FrequencyPenalty = 0.2,
        };
        // Raw scores, random draw, four nucleus arrays, three sort arrays, min-P and two penalty arrays.
        const long sampled = incremental + (12L * vocabulary + 42) * sizeof(float) + 2 * 16;
        Assert.Equal(sampled, Warm(filtered, sampled).CommitBytes);
        Assert.False(Warm(filtered, sampled - 1).Feasible);
        Assert.Equal(incremental + 16, Warm(filtered with { ForcedTokenIds = [1], MaxTokens = 1000000 }, GiB).CommitBytes);

        // The eager loop commits even the final generated token through a one-row forward.
        loaded = loaded with { Transformer = work with { PrefillPerToken = MiB } };
        TextPlacement decode = Warm(request with { Temperature = 0.7 }, GiB);
        Assert.Equal("decode", decode.HostPeakPhase);
        Assert.Equal(3 * Row + MiB + vocabulary * sizeof(float) + sizeof(int), decode.CommitBytes);
        // Sampled scores overlap the next layer's scratch. Teacher forcing reads the original row directly.
        const long scoredDecode = 3 * Row + MiB + vocabulary * sizeof(float) + sizeof(int) + 2 * 16;
        TextPlacement scoredWarm = Warm(scored, scoredDecode);
        Assert.Equal("decode", scoredWarm.HostPeakPhase);
        Assert.True(scoredWarm.Feasible, scoredWarm.Reason);
        Assert.Equal(scoredDecode, scoredWarm.CommitBytes);
        Assert.False(Warm(scored, scoredDecode - 1).Feasible);
        Assert.Equal(3 * Row + MiB + sizeof(int) + 16, Warm(scored with { ForcedTokenIds = [1] }, GiB).CommitBytes);
    }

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
    public void ReportCapAndHostShortfallsTogetherWithoutRepeatingThePhase()
    {
        MemoryPolicy policy = new() { RamLimit = "7GiB" };
        TextPlacement Plan(long? host) => CpuTransformerAdmission.Plan(Weights, Work, policy, host, 6 * GiB, 8, 7, null);
        TextPlacement refused = Plan(7 * GiB);
        Assert.False(refused.Feasible);
        Assert.Equal(2, refused.Reason.Split("CPU conversion").Length);
        Assert.Contains("RAM limit", refused.Reason);
        Assert.Contains("of RAM.", refused.Reason);
        Assert.Contains("of commit.", refused.Reason);
        TextPlacement unknown = Plan(null);
        Assert.False(unknown.Feasible);
        Assert.True(unknown.TelemetryMissing);
        Assert.Contains("RAM limit", unknown.Reason);
        Assert.Contains("host RAM is unknown", unknown.Reason);
        Assert.Contains("of commit.", unknown.Reason);
    }

    [Fact]
    public void WarmCacheCountsResidentWeightsAndPrefixOnlyAgainstTheCap()
    {
        const long growth = 16 * Row + 8 * 1024 + 7 * sizeof(int);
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
        TextPlacement blocked = Run(retained + 1, growth + reserve - 2, growth - 3);
        Assert.Contains("Raise it by 1 B.", blocked.Reason);
        Assert.Contains("Free 2 B of RAM.", blocked.Reason);
        Assert.Contains("Free 3 B of commit.", blocked.Reason);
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
