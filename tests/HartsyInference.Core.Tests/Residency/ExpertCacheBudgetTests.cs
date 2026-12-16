using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>A cache whose budget is lowered and then trimmed to the lower of the new budget and the resident bytes less a shortfall. The trim gives
/// back at least the shortfall even when protected experts sit above the lowered protected limit: protection only orders victims, so the experts
/// protected at the old budget are still evicted.</summary>
public sealed class ExpertCacheBudgetTests
{
    private const int Layers = 4, Experts = 8;

    [Fact]
    public void TrimAfterSetBudget_GivesBackTheShortfall_EvenWithProtectedExpertsAboveTheLoweredLimit()
    {
        List<Tensor> tensors = [];
        Dictionary<ExpertKey, ExpertWeights> weights = [];
        ExpertWeights Resolve(ExpertKey key)
        {
            if (weights.TryGetValue(key, out ExpertWeights? known)) return known;
            // Shapes only: the fake device never reads the bytes, so the tensors are never allocated.
            Tensor gate = new(new TensorShape(512, 2048), DType.Q4_K), up = new(new TensorShape(512, 2048), DType.Q4_K);
            Tensor down = new(new TensorShape(2048, 512), DType.Q5_K);
            tensors.AddRange([gate, up, down]);
            return weights[key] = new ExpertWeights(key, new ExpertMatrix(gate), new ExpertMatrix(down), new ExpertMatrix(up));
        }
        long expertBytes = Resolve(new ExpertKey(0, 0)).Bytes;
        FakeBudgetCache cache = new(expertBytes * Layers * Experts);
        MoeExpertOffload offload = new(cache, new NullRunner(), new DecayedLfuHysteresisPolicy(0.99, 0.25));
        try
        {
            for (int l = 0; l < Layers; l++) offload.RegisterLayer(l, Experts, Resolve);
            offload.Seed([.. Enumerable.Range(0, Layers).Select(static l => (l, Experts))], Experts);
            // Acquiring resident experts protects them: 24 of the 32 at this budget, above the 0.8 limit once the budget falls to 16 experts.
            ExpertKey[] hot = [.. Enumerable.Range(0, 3 * Experts).Select(static i => new ExpertKey(i / Experts, i % Experts))];
            cache.Release(cache.Acquire(hot));
            long resident = cache.ResidentBytes;
            // The reserve lowers the budget by 16 experts; the shortfall is what the device lacks. The trim goes to the lower of the new budget and
            // the resident bytes less the shortfall, as the tower's reserve asks.
            long shortfall = 6 * expertBytes, lowered = 16 * expertBytes;
            cache.SetBudget(lowered);
            long target = Math.Max(0, Math.Min(lowered, resident - shortfall));

            long gave = cache.Trim(target);

            Assert.Equal(lowered, cache.BudgetBytes);
            Assert.True(gave >= shortfall, $"the trim gave back {gave} bytes, under the {shortfall}-byte shortfall");
            Assert.True(cache.ResidentBytes <= target, $"{cache.ResidentBytes} resident bytes are above the {target}-byte target");
        }
        finally
        {
            offload.Dispose();
            foreach (Tensor tensor in tensors) tensor.Dispose();
        }
    }

    /// <summary>A device whose uploads complete at once and whose fences complete three releases after they are recorded.</summary>
    private sealed class FakeBudgetCache(long budgetBytes) : ExpertCacheBase(budgetBytes)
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
