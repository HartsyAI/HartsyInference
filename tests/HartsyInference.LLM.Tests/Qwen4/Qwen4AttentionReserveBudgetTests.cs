using System.Text.RegularExpressions;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The attention caches a state preallocates for <see cref="Qwen4LoadOptions.ReservedContextTokens"/> are charged where the load
/// sizes device memory: each resident stage's budget check (<c>PlaceResidentStages</c>) and the single-device expert-cache budget
/// (<see cref="Qwen4Model.ExpertOffloadBudgetBytes"/>). Device stages are <see cref="Qwen4ShardedTrunkTests.StageGuard"/> stand-ins that
/// report a CUDA kind and a memory reading, so the budgets run on the CPU lane.</summary>
public sealed class Qwen4AttentionReserveBudgetTests
{
    private const long Gib = 1L << 30;
    private static readonly string TinyModel = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny", "model");

    [Fact]
    public void AttentionReserveBytes_ChargesEachFullAttentionLayerOfTheRange()
    {
        const int context = 100_000;
        Qwen4Config cfg = TinyConfig();
        long perLayer = Qwen4Config.AttentionLayerReserveBytes(context, cfg.NumKvHeads, cfg.HeadDim, cfg.HiddenSize, cfg.IndexerBudget,
            cfg.IndexerCompressRatio, cfg.IndexerHeadDim);
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(TinyModel, LlmPlacement.Single(cpu, cfg.NumLayers),
            new Qwen4LoadOptions { ReservedContextTokens = context });
        using Qwen4Model unreserved = Qwen4Model.Load(TinyModel, cpu);

        Assert.Equal(context, model.ReservedContextTokens);
        for (int start = 0; start < cfg.NumLayers; start++)
        {
            for (int end = start; end <= cfg.NumLayers; end++)
            {
                int attention = Enumerable.Range(start, end - start).Count(i => !cfg.IsLinear(i));
                Assert.Equal(attention * perLayer, model.AttentionReserveBytes(start, end));
                Assert.Equal(0, unreserved.AttentionReserveBytes(start, end));
            }
        }
        Assert.True(model.AttentionReserveBytes(0, cfg.NumLayers) > 0, "the fixture has no full-attention layer");
    }

    [Fact]
    public void LoadOptions_RefuseANegativeReservedContext() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new Qwen4LoadOptions { ReservedContextTokens = -1 });

    /// <summary>The expert cache sized at load leaves the reserve free: at a long planned context the budget is exactly the reserve smaller
    /// than with none, and a reserve past the free memory leaves no cache rather than a negative one.</summary>
    [Fact]
    public void ExpertOffloadBudget_LeavesRoomForTheAttentionReserve_AtALongContext()
    {
        // WeightBytes -1 counts every non-expert weight as uploaded, so the budget is free memory less the margin and the reserve.
        DeviceMemoryUsage memory = new(20 * Gib, 24 * Gib, -1, -1, -1, -1);
        long margin = Math.Max(4 * Gib, memory.TotalBytes / 10);
        long budget0 = OffloadBudget(0, memory, out long reserve0, out long marks);
        long budgetLong = OffloadBudget(1 << 20, memory, out long reserveLong, out _);

        Assert.Equal(0, reserve0);
        // A prefill can hold the active state and a retry copy alongside every retained conversation mark.
        Qwen4Config cfg = TinyConfig();
        int linear = Enumerable.Range(0, cfg.NumLayers).Count(cfg.IsLinear);
        Assert.True(linear > 0, "the fixture has no Gated DeltaNet layer");
        Assert.Equal((Qwen4Model.MarksKept + 2L) * linear * cfg.DeltaNetStateBytes(), marks);
        Assert.Equal(memory.FreeBytes - margin - marks, budget0);
        Assert.True(reserveLong > 256L << 20, $"a 1M-token reserve is only {reserveLong} bytes");
        Assert.Equal(budget0 - reserveLong, budgetLong);
        Assert.Equal(0, OffloadBudget(int.MaxValue, memory, out long huge, out _));
        Assert.True(huge > budget0);
    }

    /// <summary>A resident stage's budget check counts the reserve of the full-attention layers it holds: two refused loads that differ only
    /// in the planned context report needs that differ by the reserve.</summary>
    [Fact]
    public void ResidentStage_NeedIncludesTheAttentionReserve()
    {
        // 3 GiB of headroom leaves a 1 MiB budget, so both loads are refused and report their need.
        DeviceMemoryUsage memory = new(3 * Gib + (1L << 20), 16 * Gib, -1, -1, -1, -1);
        const int shorter = 1 << 20, longer = 1 << 22;
        long needShort = RefusedNeedMb(shorter, memory, out long reserveShort);
        long needLong = RefusedNeedMb(longer, memory, out long reserveLong);
        Assert.True(needShort >= reserveShort >> 20, $"need {needShort} MB is below the {reserveShort >> 20} MB reserve");
        Assert.InRange(needLong - needShort, ((reserveLong - reserveShort) >> 20) - 1, ((reserveLong - reserveShort) >> 20) + 1);
    }

    /// <summary>A split charges each stage only its own layers' reserve: the first stage of the tiny trunk holds no full-attention layer, so
    /// a reserve that refuses the second stage leaves the first within its budget.</summary>
    [Fact]
    public void SplitStage_IsChargedOnlyItsOwnAttentionLayers()
    {
        Qwen4Config cfg = TinyConfig();
        Assert.True(cfg.IsLinear(0) && cfg.IsLinear(1) && !cfg.IsLinear(3), "the tiny trunk's layer types changed");
        DeviceMemoryUsage memory = new(8 * Gib, 16 * Gib, -1, -1, -1, -1);
        const int context = 1 << 25;   // about 8 GiB for the one attention layer, past the 5 GiB budget
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target0 = new CpuBackend();
        using IBackend target1 = new CpuBackend();
        IBackend first = Qwen4ShardedTrunkTests.StageGuard.Create(target0, loaded.Matrices, DeviceKind.Cuda(0), memory);
        IBackend second = Qwen4ShardedTrunkTests.StageGuard.Create(target1, loaded.Matrices, DeviceKind.Cuda(1), memory);
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4Model.FromWeights(
            new LlmPlacement([new LlmStage(first, 0, 2), new LlmStage(second, 2, 4)]), loaded,
            new Qwen4LoadOptions { ResidentWeights = true, ReservedContextTokens = context }));
        Assert.Contains("layers [2,4) and lm_head", ex.Message);
        foreach (IDisposable d in loaded.Owned) d.Dispose();
    }

    private static Qwen4Config TinyConfig() => Qwen4Config.FromJson(File.ReadAllText(Path.Combine(TinyModel, "config.json")));

    private static long OffloadBudget(int context, DeviceMemoryUsage memory, out long reserve, out long marks)
    {
        Qwen4Config cfg = TinyConfig();
        using IBackend target = new CpuBackend();
        IBackend device = Qwen4ShardedTrunkTests.StageGuard.Create(target, [], DeviceKind.Cuda(0), memory);
        using Qwen4Model model = Qwen4Model.FromWeights(LlmPlacement.Single(device, cfg.NumLayers),
            Qwen4ReferenceModel.LoadWeights(TinyModel, null), new Qwen4LoadOptions { ReservedContextTokens = context });
        reserve = model.AttentionReserveBytes(0, cfg.NumLayers);
        marks = model.RecurrentReserveBytes(0, cfg.NumLayers);
        return model.ExpertOffloadBudgetBytes();
    }

    private static long RefusedNeedMb(int context, DeviceMemoryUsage memory, out long reserve)
    {
        Qwen4Config cfg = TinyConfig();
        int attention = Enumerable.Range(0, cfg.NumLayers).Count(i => !cfg.IsLinear(i));
        reserve = attention * Qwen4Config.AttentionLayerReserveBytes(context, cfg.NumKvHeads, cfg.HeadDim, cfg.HiddenSize, cfg.IndexerBudget,
            cfg.IndexerCompressRatio, cfg.IndexerHeadDim);
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target = new CpuBackend();
        IBackend device = Qwen4ShardedTrunkTests.StageGuard.Create(target, loaded.Matrices, DeviceKind.Cuda(0), memory);
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4Model.FromWeights(LlmPlacement.Single(device, cfg.NumLayers),
            loaded, new Qwen4LoadOptions { ResidentWeights = true, ReservedContextTokens = context }));
        foreach (IDisposable d in loaded.Owned) d.Dispose();
        Match need = Regex.Match(ex.Message, @"need (\d+) MB");
        Assert.True(need.Success, ex.Message);
        return long.Parse(need.Groups[1].Value);
    }
}
