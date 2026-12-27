using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Generic GGUF requests on the fixed-cache pipeline, including changes after a model has loaded.</summary>
public sealed class TransformerContextTests
{
    private const long GiB = 1L << 30;
    private const long Row = 1L << 16;
    private const long Scratch = 1024;
    private const long Reserve = TextPlacementPlanner.ReserveBytes;
    private const int Prompt = 8;
    private const long Before = 8192 * Row + Prompt * Scratch;
    private static TextRequest Request => new() { Messages = [], MaxTokens = 8, PrefixCacheCapacityHint = 65536, PrefixCacheKey = "prefix" };
    private static TextPlacement Loaded => new(TextPlacementMode.Gpu, true, ["cuda:0"], 0, 4 * GiB + Before + Reserve, 12 * GiB, "cold")
    {
        ContextTokens = 8192,
        Transformer = new TransformerContext(131072, 4, 8192, Row, Scratch, Prompt * Scratch),
        DeviceBudgets = [new("cuda:0", 4 * GiB + Before + Reserve, 12 * GiB, Reserve)],
    };

    [Fact]
    public void CapacityMatchesTeacherForcingExtraRowAndFreshPrefixAllocation()
    {
        TextRequest forced = Request with { ForcedTokenIds = new int[9000], PrefixCacheCapacityHint = null };
        Assert.Equal(9009, TransformerContext.Capacity(forced, Prompt, 65536, 0));
        Assert.Equal(65536, TransformerContext.Capacity(Request, Prompt, 65536, 0));
        Assert.Equal(17, TransformerContext.Capacity(Request with { PrefixCacheCapacityHint = null }, Prompt, 65536, 0));
        Assert.Throws<ArgumentException>(() => TransformerContext.Capacity(forced, Prompt, 8192, 0));
        Assert.Throws<ArgumentException>(() => TransformerContext.Capacity(Request, Prompt, 65536, 8192));
        Assert.False(TextService.ScheduledRouteAllowed(Request with { PrefixCacheKey = null }, false));
    }

    [Fact]
    public void WarmHintReservesActualRowsAndPromptScratchWithoutPayingAgainForWeights()
    {
        long kvAndScratch = 65536 * Row + Prompt * Scratch;
        long need = kvAndScratch + Reserve;
        TextPlacement Forecast(long? free, long? commit) =>
            TextService.ForecastTransformerRun(Loaded, Request, Prompt, 0, [free], commit);
        TextPlacement fit = Forecast(need, kvAndScratch);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(65536, fit.ContextTokens);
        Assert.Equal(need, fit.RequiredBytes);
        Assert.Equal(kvAndScratch, fit.CommitBytes);
        Assert.Contains("cuda:0", Forecast(need - 1, null).Reason);
        Assert.Contains("host commit", Forecast(need, kvAndScratch - 1).Reason);
        Assert.True(Forecast(null, null).TelemetryMissing);
        Assert.False(Forecast(0, null).TelemetryMissing);
    }

    [Fact]
    public void DrainedSchedulerCountsAgainstWarmLimitButNotLiveFreeMemory()
    {
        using PagedKvPool pool = new(4, 2, [8, 16, 8, 16], 32, 64);
        TextDeviceSlot slot = new() { SchedulerPool = pool };
        Assert.Equal(0, slot.RetainedKvBytes);
        int page = pool.AllocatePage();
        CpuBackend backend = new();
        pool.Prepare(backend, 0);
        pool.Prepare(backend, 1);
        pool.FreePage(page);
        Assert.Equal(pool.MaxPages, pool.FreePageCount);
        // Two layers grew to five pages each. The other two have no buffers.
        const long held = 2L * sizeof(float) * 2 * (8 + 16) * 32 * 5;
        Assert.Equal(held, slot.RetainedKvBytes);

        const long run = 65536 * Row + Prompt * Scratch;
        const long cap = 4 * GiB + run + Reserve + held;
        TextPlacement Forecast(long limit)
        {
            TextRequest request = Request with { Memory = new MemoryPolicy { VramLimit = limit.ToString(System.Globalization.CultureInfo.InvariantCulture) } };
            return TextService.ForecastTransformerRun(Loaded, request, Prompt, 0, [run + Reserve], run, retainedBytes: slot.RetainedKvBytes);
        }

        Assert.True(Forecast(cap).Feasible);
        TextPlacement shortByOne = Forecast(cap - 1);
        Assert.False(shortByOne.Feasible);
        Assert.Contains("VRAM limit", shortByOne.Reason);
        Assert.Equal(run + Reserve, shortByOne.RequiredBytes);
        Assert.Equal(run, shortByOne.CommitBytes);
    }

    [Fact]
    public void WarmTeacherForcingEnforcesTheRealCompletionAndConfiguredContext()
    {
        TextRequest request = Request with { ForcedTokenIds = new int[12000], PrefixCacheCapacityHint = null, MaxTokens = 1 };
        TextPlacement plan = TextService.ForecastTransformerRun(Loaded, request, Prompt, 0, [8 * GiB], null);
        Assert.Equal(12000, plan.MaxNewTokens);
        Assert.Equal(12009, plan.ContextTokens);
        Assert.Equal(12009 * Row + Prompt * Scratch + Reserve, plan.RequiredBytes);
        Assert.Throws<ArgumentException>(() => TextService.ForecastTransformerRun(Loaded, request, Prompt, 8192, [8 * GiB], null));
    }

    [Fact]
    public void WarmSplitChargesTheRealLayerCutsAndChecksTheLimitAgainstResidentWeights()
    {
        TextPlacement split = Loaded with
        {
            Mode = TextPlacementMode.Split,
            Devices = ["cuda:0", "cuda:1"],
            Stages = [new("cuda:0", 0, 1), new("cuda:1", 1, 4)],
            DeviceBudgets =
            [
                new("cuda:0", GiB + Reserve + 8192 * Row / 4 + Prompt * Scratch, 12 * GiB, Reserve),
                new("cuda:1", 3 * GiB + Reserve + 8192 * Row * 3 / 4 + Prompt * Scratch, 12 * GiB, Reserve),
            ],
        };
        long small = GiB + Reserve + Prompt * Scratch;
        long large = 3 * GiB + Reserve + Prompt * Scratch;
        TextPlacement fit = TextService.ForecastTransformerRun(split, Request, Prompt, 0, [small, large], null);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(small, fit.DeviceBudgets![0].RequiredBytes);
        Assert.Equal(large, fit.DeviceBudgets[1].RequiredBytes);
        TextPlacement oneShort = TextService.ForecastTransformerRun(split, Request, Prompt, 0, [small + GiB, large - 1], null);
        Assert.False(oneShort.Feasible);
        Assert.Contains("cuda:1", oneShort.Reason);
        TextRequest capped = Request with { Memory = new MemoryPolicy { VramLimit = "7GiB" } };
        TextPlacement cap = TextService.ForecastTransformerRun(split, capped, Prompt, 0, [small, large], null);
        Assert.False(cap.Feasible);
        Assert.Contains("VRAM limit", cap.Reason);
    }
}
