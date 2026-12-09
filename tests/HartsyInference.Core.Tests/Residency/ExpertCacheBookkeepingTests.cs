using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>The expert offload's per-layer bookkeeping (<see cref="ExpertScheduler.Plan"/>, the lease release, <see cref="MoeExpertOffload.AfterLayer"/>)
/// at the Qwen4-35B-A3B scale: 40 layers of 256 experts, a cache holding three quarters of them, skewed routing of 8 experts per token so the
/// cache admits and evicts every step. A fake device whose fences complete three releases later stands in for the GPU. The decisions are
/// pinned by a digest of every step's misses and the final resident set, so a faster cache must decide exactly as the original did.</summary>
public sealed class ExpertCacheBookkeepingTests(ITestOutputHelper output)
{
    private const int Layers = 40, Experts = 256, TopK = 8;

    // Digest of the original implementation's decisions (the sorted candidate list) over the 60-token run below, 14 evictions; any change
    // to admission or eviction moves it.
    private const ulong ExpectedDigest = 0x16ED45F1E6152158;

    [Fact]
    public void Decisions_MatchTheReferenceDigest()
    {
        (ulong digest, _) = Run(tokens: 60);
        output.WriteLine($"digest {digest:X16}");
        Assert.Equal(ExpectedDigest, digest);
    }

    [Fact]
    [Trait("Category", "Slow")]
    public void Bookkeeping_MicrosecondsPerLayerCall()
    {
        Run(tokens: 30);
        (ulong digest, double microseconds) = Run(tokens: 200);
        output.WriteLine($"digest {digest:X16}; plan + release + admission: {microseconds:F1} us per layer call, {microseconds * Layers / 1000:F2} ms per token");
    }

    private static (ulong Digest, double MicrosecondsPerLayer) Run(int tokens)
    {
        List<Tensor> tensors = [];
        Dictionary<ExpertKey, ExpertWeights> weights = [];
        ExpertWeights Resolve(ExpertKey key)
        {
            if (weights.TryGetValue(key, out ExpertWeights? w)) return w;
            // Shapes only: the fake device never reads the bytes, so the tensors are never allocated.
            Tensor gate = new(new TensorShape(512, 2048), DType.Q4_K), up = new(new TensorShape(512, 2048), DType.Q4_K);
            Tensor down = new(new TensorShape(2048, 512), DType.Q5_K);
            tensors.AddRange([gate, up, down]);
            return weights[key] = new ExpertWeights(key, new ExpertMatrix(gate), new ExpertMatrix(down), new ExpertMatrix(up));
        }
        long expertBytes = Resolve(new ExpertKey(0, 0)).Bytes;
        FakeDeviceCache cache = new(expertBytes * Layers * Experts * 3 / 4);
        MoeExpertOffload offload = new(cache, new NullRunner(), new DecayedLfuHysteresisPolicy(0.99996, 0.25));
        try
        {
            for (int l = 0; l < Layers; l++) offload.RegisterLayer(l, Experts, Resolve);
            offload.Seed([.. Enumerable.Range(0, Layers).Select(static l => (l, Experts))], Experts * 3 / 4);
            int[] counts = new int[Experts];
            bool[] resident = new bool[Experts];
            ExpertKey[] keys = new ExpertKey[Experts];
            ExpertAssignment[] plan = new ExpertAssignment[Experts];
            List<ExpertKey> misses = new(Experts);
            ExpertLease lease = new();
            int[] ids = new int[TopK];
            Random rng = new(1234);
            ulong digest = 14695981039346656037UL;
            long ticks = 0;
            for (int t = 0; t < tokens; t++)
            {
                for (int l = 0; l < Layers; l++)
                {
                    // Skewed routing: a hot core per layer plus a long tail, as real routers show. The core drifts every 20 tokens and starts
                    // outside the seeded experts, so hot misses are admitted and displace residents of other layers throughout the run.
                    int core = 160 + (t / 20 + l) * 37 % 96;
                    for (int j = 0; j < TopK; j++)
                    {
                        int e;
                        do e = rng.NextDouble() < 0.6 ? (core + rng.Next(32)) % Experts : rng.Next(Experts);
                        while (Array.IndexOf(ids, e, 0, j) >= 0);
                        ids[j] = e;
                    }
                    long start = Stopwatch.GetTimestamp();
                    ExpertScheduler.Plan(offload.Cache, ids, l, 0, Experts, offload.Policy, counts, resident, keys, plan, misses, lease);
                    lease.Dispose();
                    foreach (ExpertKey miss in misses) digest = (digest ^ (ulong)(miss.Layer * Experts + miss.Expert)) * 1099511628211UL;
                    offload.AfterLayer(misses);
                    ticks += Stopwatch.GetTimestamp() - start;
                }
            }
            bool[] present = new bool[Layers * Experts];
            ExpertKey[] all = [.. Enumerable.Range(0, Layers * Experts).Select(static i => new ExpertKey(i / Experts, i % Experts))];
            cache.LookupResident(all, present);
            for (int i = 0; i < present.Length; i++) digest = (digest ^ (present[i] ? (ulong)i + 1 : 0UL)) * 1099511628211UL;
            ExpertCacheStats stats = cache.Stats;
            digest = (digest ^ (ulong)stats.Evictions) * 1099511628211UL;
            digest = (digest ^ (ulong)stats.Prefetches) * 1099511628211UL;
            return (digest, ticks * 1e6 / Stopwatch.Frequency / ((double)tokens * Layers));
        }
        finally
        {
            offload.Dispose();
            foreach (Tensor t in tensors) t.Dispose();
        }
    }

    /// <summary>A device whose uploads complete at once and whose fences complete three releases after they are recorded.</summary>
    private sealed class FakeDeviceCache(long budgetBytes) : ExpertCacheBase(budgetBytes)
    {
        private long _fences;

        protected override object? BeginUpload(ExpertWeights weights) => null;

        protected override void AwaitUpload(object pending) { }

        protected override void Evict(ExpertWeights weights) { }

        protected override object RecordFence() => ++_fences;

        protected override bool IsFenceDone(object fence) => (long)fence <= _fences - 3;

        protected override void WaitFence(object fence) { }

        protected override void DestroyFence(object fence) { }

        protected override void Drain() { }
    }

    private sealed class NullRunner : IExpertHostRunner
    {
        public void Run(ExpertProgram program, ExpertKey key, ReadOnlySpan<float> x, int rows, Span<float> y) => y.Clear();
    }
}
