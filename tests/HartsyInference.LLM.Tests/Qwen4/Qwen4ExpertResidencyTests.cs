using HartsyInference.Core.Tensors;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The routed-expert cache's bookkeeping: hits, misses and evictions, and which weights each eviction releases. The release is
/// recorded by a stub, so the counts are checked without a device.</summary>
public sealed class Qwen4ExpertResidencyTests
{
    private const int ValuesPerTensor = 16;          // 64 bytes each; an expert is three tensors, 192 bytes
    private const long BytesPerExpert = 3 * ValuesPerTensor * sizeof(float);

    [Fact]
    public void Budgetless_LeavesEverythingResident_AndCountsNoEvictions()
    {
        List<int> released = [];
        Qwen4ExpertResidency cache = new(long.MaxValue, weights => released.Add(ExpertOf(weights)));

        for (int pass = 0; pass < 2; pass++)
        {
            cache.BeginLayer();
            foreach (int e in new[] { 1, 2, 3 }) cache.Use(0, e, Weights(e));
            cache.EndLayer();
        }

        Qwen4ExpertResidency.Counters stats = cache.Stats;
        Assert.Equal(3, stats.Misses);
        Assert.Equal(3, stats.Hits);
        Assert.Equal(0, stats.Evictions);
        Assert.Equal(3, stats.ResidentExperts);
        Assert.Equal(3 * BytesPerExpert, stats.ResidentBytes);
        Assert.Empty(released);
    }

    [Fact]
    public void Budget_EvictsLeastRecentlyUsed_AndNeverAnExpertTheCurrentCallUses()
    {
        List<int> released = [];
        Qwen4ExpertResidency cache = new(2 * BytesPerExpert, weights => released.Add(ExpertOf(weights)));

        // Call 1: experts 1 and 2 fill the budget exactly; nothing is released.
        cache.BeginLayer();
        cache.Use(0, 1, Weights(1));
        cache.Use(0, 2, Weights(2));
        cache.EndLayer();
        Assert.Empty(released);

        // Call 2: expert 1 is a hit (now most recent); expert 3 is a miss that overflows the budget. Expert 2, the least recent, is
        // released; the experts of this call are pinned while it runs.
        cache.BeginLayer();
        cache.Use(0, 1, Weights(1));
        cache.Use(0, 3, Weights(3));
        cache.EndLayer();
        Assert.Equal(new[] { 2 }, released);

        // Call 3: expert 2 comes back (a miss) and the budget overflows again; the least recent resident, expert 1, is released.
        cache.BeginLayer();
        cache.Use(0, 2, Weights(2));
        cache.EndLayer();
        Assert.Equal(new[] { 2, 1 }, released);

        Qwen4ExpertResidency.Counters stats = cache.Stats;
        Assert.Equal(1, stats.Hits);
        Assert.Equal(4, stats.Misses);
        Assert.Equal(2, stats.Evictions);
        Assert.Equal(2, stats.ResidentExperts);
        Assert.Equal(2 * BytesPerExpert, stats.ResidentBytes);
    }

    [Fact]
    public void ZeroBudget_ReleasesEachExpertAtTheEndOfItsCall()
    {
        List<int> released = [];
        Qwen4ExpertResidency cache = new(0, weights => released.Add(ExpertOf(weights)));

        cache.BeginLayer();
        cache.Use(0, 4, Weights(4));
        cache.Use(0, 5, Weights(5));
        Assert.Empty(released);          // pinned while its call runs
        cache.EndLayer();

        Assert.Equal(new[] { 4, 5 }.OrderBy(e => e).ToArray(), released.OrderBy(e => e).ToArray());
        Qwen4ExpertResidency.Counters stats = cache.Stats;
        Assert.Equal(0, stats.Hits);
        Assert.Equal(2, stats.Misses);
        Assert.Equal(2, stats.Evictions);
        Assert.Equal(0, stats.ResidentExperts);
        Assert.Equal(0, stats.ResidentBytes);
    }

    [Fact]
    public void Budget_ExpertUsedThisCallAtTheLruTail_IsPinnedUntilTheCallEnds()
    {
        List<int> released = [];
        Qwen4ExpertResidency cache = new(2 * BytesPerExpert, weights => released.Add(ExpertOf(weights)));

        // One call uses four experts against a two-expert budget. After the last miss the least-recently-used order is
        // [4, 3, 2, 1]: expert 1 sits at the tail, but every resident belongs to the call in progress, so nothing may be released yet.
        cache.BeginLayer();
        foreach (int e in new[] { 1, 2, 3, 4 }) cache.Use(0, e, Weights(e));
        Assert.Empty(released);

        // At the call's end the budget holds again: the two least recently used experts go, the two most recent stay.
        cache.EndLayer();
        Assert.Equal(new[] { 1, 2 }, released);
        Assert.Equal(2, cache.Stats.ResidentExperts);
        Assert.Equal(2 * BytesPerExpert, cache.Stats.ResidentBytes);
    }

    [Fact]
    public void Clear_ReleasesEveryResidentExpert()
    {
        List<int> released = [];
        Qwen4ExpertResidency cache = new(long.MaxValue, weights => released.Add(ExpertOf(weights)));
        cache.BeginLayer();
        cache.Use(1, 0, Weights(0));
        cache.Use(1, 7, Weights(7));
        cache.EndLayer();

        cache.Clear();

        Assert.Equal(new[] { 0, 7 }.OrderBy(e => e).ToArray(), released.OrderBy(e => e).ToArray());
        Assert.Equal(0, cache.Stats.ResidentExperts);
        Assert.Equal(0, cache.Stats.ResidentBytes);
    }

    [Fact]
    public void DeviceBytes_ResidentBytesFollowsWhatTheBackendReports()
    {
        List<int> released = [];
        Dictionary<Tensor, long> reported = [];
        IReadOnlyList<Tensor> weights = Weights(1);
        foreach (Tensor t in weights) reported[t] = 16;    // 48 real bytes per expert against the 192-byte estimate
        Qwen4ExpertResidency cache = new(long.MaxValue, ws => released.Add(ExpertOf(ws)),
            t => reported.TryGetValue(t, out long b) ? b : -1);

        cache.BeginLayer();
        cache.Use(0, 1, weights);
        cache.EndLayer();
        Assert.Equal(48, cache.Stats.ResidentBytes);

        // A cast the next call's GEMMs build shows up in the end-of-call refresh, on a hit as on a miss.
        foreach (Tensor t in weights) reported[t] = 32;
        cache.BeginLayer();
        cache.Use(0, 1, weights);
        cache.EndLayer();
        Assert.Equal(96, cache.Stats.ResidentBytes);
    }

    /// <summary>The three projections of expert <paramref name="e"/>. Each tensor's first value carries the expert index, so a release can be traced.</summary>
    private static IReadOnlyList<Tensor> Weights(int e)
    {
        Tensor Make()
        {
            float[] values = new float[ValuesPerTensor];
            values[0] = e;
            return HostMath.Tensor(values, ValuesPerTensor);
        }
        return [Make(), Make(), Make()];
    }

    private static int ExpertOf(IReadOnlyList<Tensor> weights) => (int)weights[0].AsReadOnlySpan<float>()[0];
}
