using System.Text.RegularExpressions;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The image tower's device bytes (<see cref="Qwen4LoadOptions.LastStageReserveBytes"/>) are charged once, to the last resident stage's
/// budget check, beside the attention reserve. Device stages are <see cref="Qwen4ShardedTrunkTests.StageGuard"/> stand-ins that report a CUDA
/// kind and a memory reading, so the budgets run on the CPU lane.</summary>
public sealed class Qwen4TowerReserveBudgetTests
{
    private const long Gib = 1L << 30;
    private const long Mib = 1L << 20;
    private static readonly string TinyModel = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny", "model");

    [Fact]
    public void LoadOptions_RefuseANegativeTowerReserve() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new Qwen4LoadOptions { LastStageReserveBytes = -1 });

    /// <summary>Two refused single-stage loads report needs that differ by the tower reserve plus the attention reserve, each counted once.</summary>
    [Fact]
    public void ResidentStage_NeedCountsTheTowerAndTheAttentionReserveOnce()
    {
        // 3 GiB of headroom leaves a 1 MiB budget, so every load is refused and reports its need.
        DeviceMemoryUsage memory = new(3 * Gib + Mib, 16 * Gib, -1, -1, -1, -1);
        const int context = 1 << 20;
        const long tower = 512 * Mib;
        long bare = RefusedNeedMb(0, 0, memory, out _);
        long withTower = RefusedNeedMb(0, tower, memory, out _);
        long both = RefusedNeedMb(context, tower, memory, out long attention);

        Assert.InRange(withTower - bare, (tower >> 20) - 1, (tower >> 20) + 1);
        Assert.True(attention > 0, "the fixture has no full-attention layer");
        Assert.InRange(both - bare, ((tower + attention) >> 20) - 1, ((tower + attention) >> 20) + 1);
    }

    /// <summary>A split charges the tower to its last stage only: a reserve past one stage's budget refuses the second stage, and the first
    /// (checked first) passes; without it both stages load.</summary>
    [Fact]
    public void SplitStage_OnlyTheLastStageIsChargedTheTower()
    {
        DeviceMemoryUsage memory = new(8 * Gib, 16 * Gib, -1, -1, -1, -1);
        Assert.Null(Record.Exception(() => LoadSplit(memory, 0)));
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => LoadSplit(memory, 6 * Gib));
        Assert.Contains("layers [2,4) and lm_head", ex.Message);
    }

    private static void LoadSplit(DeviceMemoryUsage memory, long tower)
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target0 = new CpuBackend();
        using IBackend target1 = new CpuBackend();
        IBackend first = Qwen4ShardedTrunkTests.StageGuard.Create(target0, loaded.Matrices, DeviceKind.Cuda(0), memory);
        IBackend second = Qwen4ShardedTrunkTests.StageGuard.Create(target1, loaded.Matrices, DeviceKind.Cuda(1), memory);
        try
        {
            using Qwen4Model model = Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(first, 0, 2), new LlmStage(second, 2, 4)]), loaded,
                new Qwen4LoadOptions { ResidentWeights = true, LastStageReserveBytes = tower });
        }
        finally
        {
            foreach (IDisposable d in loaded.Owned) d.Dispose();
        }
    }

    private static long RefusedNeedMb(int context, long tower, DeviceMemoryUsage memory, out long attention)
    {
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(TinyModel, "config.json")));
        int layers = Enumerable.Range(0, cfg.NumLayers).Count(i => !cfg.IsLinear(i));
        attention = context == 0 ? 0 : layers * Qwen4Config.AttentionLayerReserveBytes(context, cfg.NumKvHeads, cfg.HeadDim, cfg.HiddenSize,
            cfg.IndexerBudget, cfg.IndexerCompressRatio);
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target = new CpuBackend();
        IBackend device = Qwen4ShardedTrunkTests.StageGuard.Create(target, loaded.Matrices, DeviceKind.Cuda(0), memory);
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4Model.FromWeights(LlmPlacement.Single(device, cfg.NumLayers),
            loaded, new Qwen4LoadOptions { ResidentWeights = true, ReservedContextTokens = context, LastStageReserveBytes = tower }));
        foreach (IDisposable d in loaded.Owned) d.Dispose();
        Match need = Regex.Match(ex.Message, @"need (\d+) MB");
        Assert.True(need.Success, ex.Message);
        return long.Parse(need.Groups[1].Value);
    }
}
