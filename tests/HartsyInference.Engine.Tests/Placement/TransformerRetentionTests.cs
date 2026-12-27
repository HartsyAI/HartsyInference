using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class TransformerRetentionTests
{
    private const long Row = 65536;
    private static readonly TransformerContext Work = new(4096, 16, 16, Row, 1024, 8 * 1024);
    private static readonly TextRequest Request = new() { Messages = [], RawTokenIds = new int[8], MaxTokens = 7, PrefixCacheKey = "a" };

    [Theory]
    [InlineData(0, 16, 15)] // The final token is committed and a one-row shrink copies the other fifteen.
    [InlineData(2, 12, 12)] // At full length no copy fits. An early stop can hit the exact byte cap.
    [InlineData(2, 9, 0)]   // Even a stop just after prefill exceeds the cap and the prefix is discarded.
    [InlineData(8, 64, 0)]  // Smallest target is already at capacity.
    public void CopyBoundIncludesEarlyStopsAndRespectsDiscardAndNoShrink(int headroom, int maxRows, int expected)
    {
        Assert.Equal(expected * Row, Work.RetentionCopyBytes(Request, 16, 8, headroom, maxRows * Row + 1));
        Assert.Equal(0, Work.RetentionCopyBytes(Request with { PrefixCacheKey = null }, 16, 8, headroom, maxRows * Row));
    }

    [Fact]
    public void CapacityHintDoesNotIncreaseTheNumberOfCommittedTokens()
    {
        TextRequest forced = Request with { ForcedTokenIds = [1, 2], PrefixCacheCapacityHint = 256 };
        int rows = TransformerContext.Capacity(forced, 8, Work.Limit, 0);
        Assert.Equal(256, rows);
        Assert.Equal(13 * Row, Work.RetentionCopyBytes(forced, rows, 8, 3, long.MaxValue));
    }

    [Fact]
    public void InPlaceReuseOfALargerPrefixCanStillCopyMoreThanAFreshAllocation()
    {
        // A fresh allocation cannot shrink with 32 spare rows. Reusing the old 64-row allocation instead
        // needs room for a 47-row replacement, with no intervening 16-row fresh allocation.
        Assert.Equal(0, Work.RetentionCopyBytes(Request, 16, 8, 32, long.MaxValue));
        Assert.Equal((47 - 16) * Row, Work.RetentionCopyBytes(Request, 16, 8, 32, long.MaxValue, 64 * Row));
    }

    [Fact]
    public void ColdAndWarmCpuUseTheLargerOfPrefillAndShrink()
    {
        CpuTransformerProfile weights = new(Row, 2 * Row, 2 * Row);
        const long growth = (16 + 15) * Row + (7 + 15) * sizeof(int);
        const long reserve = 512L << 20;
        const long cold = 3 * Row + growth + reserve;
        long copy = Work.RetentionCopyBytes(Request, 16, 8, 0, long.MaxValue);
        TextPlacement Plan(long host) => CpuTransformerAdmission.Plan(weights, Work, new MemoryPolicy(),
            host, cold - Row, 8, 7, null, copy, Request);
        TextPlacement loaded = Plan(cold);
        Assert.True(loaded.Feasible, loaded.Reason);
        Assert.Equal(cold, loaded.RequiredBytes);
        Assert.Equal("prefix retention", loaded.HostPeakPhase);
        Assert.False(Plan(cold - 1).Feasible);

        TextPlacement Run(long commit) => CpuTransformerAdmission.Forecast(loaded, Request, 8, 0,
            growth + reserve, commit, 0, false, 0, long.MaxValue);
        TextPlacement warm = Run(growth);
        Assert.True(warm.Feasible, warm.Reason);
        Assert.Equal(growth, warm.CommitBytes);
        Assert.Equal("prefix retention", warm.HostPeakPhase);
        Assert.False(Run(growth - 1).Feasible);

        TextPlacement discard = CpuTransformerAdmission.Forecast(loaded, Request, 8, 0,
            growth + reserve, growth, 0, false, 0, Row);
        Assert.Equal("prefill", discard.HostPeakPhase);
        Assert.Equal(16 * Row + Work.PlannedPrefill + 7 * sizeof(int), discard.CommitBytes);
    }
}
