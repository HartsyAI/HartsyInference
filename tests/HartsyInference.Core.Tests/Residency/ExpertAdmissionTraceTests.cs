using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>Miss rates of the expert offload's admission and eviction rules on synthetic routing traces at the Qwen4-35B-A3B scale: 40 layers of
/// 256 experts, 8 routed per token, a cache holding 85 percent of them seeded in expert order as the engine seeds it, and a Zipf-like
/// popularity over a random permutation of each layer's experts. Compares the default (decayed-frequency score admission and eviction) with
/// admission after K misses and least-recently-used eviction (<see cref="MoeExpertOffload.AdmitAfterMisses"/>). Misses and uploads (admissions)
/// are counted per token after a warm-up; both move expert bytes over the bus.</summary>
public sealed class ExpertAdmissionTraceTests(ITestOutputHelper output)
{
    private const int Layers = 40, Experts = 256, TopK = 8;

    [Fact]
    public void AdmitAfterMisses_AdmitsTheKthMiss_AndEvictsTheLeastRecentlyUsed()
    {
        // Two experts fit, both of layer 0, and layer 0 routes expert 0 before expert 1. Layer 1's expert 2 misses once (not admitted), then a
        // second time, which admits it and evicts the least recently used resident of another layer: layer 0's expert 0.
        (MoeExpertOffload offload, FakeDeviceCache cache) = Build(layers: 2, budgetExperts: 1, new LruResidencyPolicy(), admitAfter: 2);
        using (offload)
        {
            offload.Seed([(0, Experts)], 2);
            Assert.Empty(Step(offload, 0, [0]));
            Assert.Empty(Step(offload, 0, [1]));
            Assert.Equal([new ExpertKey(1, 2)], Step(offload, 1, [2]));
            Assert.Equal(0, cache.Stats.Evictions);
            Assert.Equal([new ExpertKey(1, 2)], Step(offload, 1, [2]));
            Assert.Equal(1, cache.Stats.Evictions);
            Assert.Empty(Step(offload, 1, [2]));
            bool[] present = new bool[3];
            cache.LookupResident([new ExpertKey(0, 0), new ExpertKey(0, 1), new ExpertKey(1, 2)], present);
            Assert.Equal([false, true, true], present);
        }
    }

    [Fact]
    public void AdmitAfterMisses_AFillRestartsTheCount_SoAnEvictedExpertMissesKTimesAgain()
    {
        // Room for two: layer 0's experts 0 and 1 are admitted as fills on their first miss. Layer 1's expert 2 then misses twice and evicts the
        // least recently used, expert 0. Expert 0's next miss is its first since it was admitted, so with K = 2 it must not displace anything.
        (MoeExpertOffload offload, FakeDeviceCache cache) = Build(layers: 2, budgetExperts: 1, new LruResidencyPolicy(), admitAfter: 2);
        using (offload)
        {
            Step(offload, 0, [0]);
            Step(offload, 0, [1]);
            Step(offload, 1, [2]);
            Step(offload, 1, [2]);
            Assert.Equal(1, cache.Stats.Evictions);

            Assert.Equal([new ExpertKey(0, 0)], Step(offload, 0, [0]));
            Assert.Equal(1, cache.Stats.Evictions);
            bool[] present = new bool[3];
            cache.LookupResident([new ExpertKey(0, 0), new ExpertKey(0, 1), new ExpertKey(1, 2)], present);
            Assert.Equal([false, true, true], present);
        }
    }

    [Theory]
    [Trait("Category", "Slow")]
    [InlineData(0.8)]
    [InlineData(1.1)]
    public void MissRates_DefaultAgainstAdmitAfterMisses(double zipf)
    {
        output.WriteLine($"Zipf exponent {zipf}; cache 85% of {Layers}x{Experts} experts; misses and admissions per token over 2000 tokens after 300");
        Report("default (score >= 8, decayed-LFU victim)", Simulate(zipf, new DecayedLfuHysteresisPolicy(0.99996, 0.25), admitAfter: 0));
        foreach (int k in new[] { 1, 2, 4, 8 })
            Report($"admit after {k} misses, LRU victim", Simulate(zipf, new LruResidencyPolicy(), k));
    }

    private void Report(string name, (double Misses, double Admitted) rate) =>
        output.WriteLine($"{name}: {rate.Misses:F2} misses, {rate.Admitted:F2} admissions per token");

    private static (double Misses, double Admitted) Simulate(double zipf, IRankedResidencyPolicy policy, int admitAfter)
    {
        const int warmup = 300, tokens = 2000;
        (MoeExpertOffload offload, FakeDeviceCache _) = Build(Layers, Experts * Layers * 85 / 100 / Layers, policy, admitAfter);
        using (offload)
        {
            offload.Seed([.. Enumerable.Range(0, Layers).Select(static l => (l, Experts))], Experts * 85 / 100);
            Random rng = new(42);
            int[][] permutation = [.. Enumerable.Range(0, Layers).Select(_ => Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).ToArray())];
            double[] cumulative = new double[Experts];
            double total = 0;
            for (int r = 0; r < Experts; r++) cumulative[r] = total += 1.0 / Math.Pow(r + 1, zipf);
            long misses = 0, admittedBefore = 0;
            int[] ids = new int[TopK];
            for (int t = 0; t < warmup + tokens; t++)
            {
                if (t == warmup) admittedBefore = offload.Stats.Admitted;
                for (int l = 0; l < Layers; l++)
                {
                    for (int j = 0; j < TopK; j++)
                    {
                        int e;
                        do
                        {
                            int rank = Array.BinarySearch(cumulative, rng.NextDouble() * total);
                            e = permutation[l][rank < 0 ? ~rank : rank];
                        }
                        while (Array.IndexOf(ids, e, 0, j) >= 0);
                        ids[j] = e;
                    }
                    List<ExpertKey> missed = Step(offload, l, ids);
                    if (t >= warmup) misses += missed.Count;
                }
            }
            return ((double)misses / tokens, (double)(offload.Stats.Admitted - admittedBefore) / tokens);
        }
    }

    private static readonly int[] Counts = new int[Experts];
    private static readonly bool[] Resident = new bool[Experts];
    private static readonly ExpertKey[] Keys = new ExpertKey[Experts];
    private static readonly ExpertAssignment[] Plan = new ExpertAssignment[Experts];
    private static readonly ExpertLease Lease = new();

    /// <summary>One layer call as the offload runs it: plan (pins and access scores), release, then admission of the misses.</summary>
    private static List<ExpertKey> Step(MoeExpertOffload offload, int layer, int[] ids)
    {
        List<ExpertKey> misses = new(Experts);
        ExpertScheduler.Plan(offload.Cache, ids, layer, 0, Experts, offload.Policy, Counts, Resident, Keys, Plan, misses, Lease);
        Lease.Dispose();
        List<ExpertKey> copy = [.. misses];
        offload.AfterLayer(misses);
        return copy;
    }

    private static (MoeExpertOffload, FakeDeviceCache) Build(int layers, int budgetExperts, IRankedResidencyPolicy policy, int admitAfter)
    {
        Dictionary<ExpertKey, ExpertWeights> weights = [];
        ExpertWeights Resolve(ExpertKey key)
        {
            if (weights.TryGetValue(key, out ExpertWeights? w)) return w;
            // Shapes only: the fake device never reads the bytes, so the tensors are never allocated.
            Tensor gate = new(new TensorShape(512, 2048), DType.Q4_K), up = new(new TensorShape(512, 2048), DType.Q4_K);
            Tensor down = new(new TensorShape(2048, 512), DType.Q5_K);
            return weights[key] = new ExpertWeights(key, new ExpertMatrix(gate), new ExpertMatrix(down), new ExpertMatrix(up));
        }
        FakeDeviceCache cache = new(Resolve(new ExpertKey(0, 0)).Bytes * budgetExperts * layers);
        MoeExpertOffload offload = new(cache, host: null, policy) { AdmitAfterMisses = admitAfter };
        for (int l = 0; l < layers; l++) offload.RegisterLayer(l, Experts, Resolve);
        return (offload, cache);
    }

    /// <summary>A device whose uploads complete at once and whose fences complete at once.</summary>
    private sealed class FakeDeviceCache(long budgetBytes) : ExpertCacheBase(budgetBytes)
    {
        protected override object? BeginUpload(ExpertWeights weights) => null;

        protected override void AwaitUpload(object pending) { }

        protected override void Evict(ExpertWeights weights) { }

        protected override object RecordFence() => new();

        protected override bool IsFenceDone(object fence) => true;

        protected override void WaitFence(object fence) { }

        protected override void DestroyFence(object fence) { }

        protected override void Drain() { }
    }
}
