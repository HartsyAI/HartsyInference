using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

/// <summary>The ring-window key/value cache and distance-weighted values against a naive full-history reference: the window, the
/// wrap, grouped heads, sink logits, and the weights applied after the softmax without renormalising.</summary>
public sealed class RingKvCacheTests : IDisposable
{
    private readonly CpuBackend _backend = new();

    public void Dispose() => _backend.Dispose();

    [Fact]
    public void A120StepWindowOf50PastKeysMatchesTheFullHistory()
    {
        // 50 past keys and the current one: capacity 51, wrapping twice in 120 steps.
        float[] max = RunAgainstReference(_backend, steps: 120, past: 50, heads: 4, kvHeads: 2, dim: 8, sinks: true,
            weight: null, seed: 11);
        Assert.True(max[0] < 2e-6f, $"max |d| {max[0]}");
    }

    [Fact]
    public void DistanceWeightsFollowTimeOrderAcrossTheWrapWithASink()
    {
        // A short window wraps many times; every step's weights must follow the age of each key, not its slot.
        static float Keep(int d) => DistanceWeightedValues.KeepProbability(0.999f, 0.9f, d);
        float[] max = RunAgainstReference(_backend, steps: 23, past: 5, heads: 2, kvHeads: 2, dim: 4, sinks: true,
            weight: Keep, seed: 5);
        Assert.True(max[0] < 2e-6f, $"max |d| {max[0]}");
    }

    [Fact]
    public void DistanceWeightsOn120StepsOfWindow50MatchTheReference()
    {
        static float Keep(int d) => DistanceWeightedValues.KeepProbability(0.999f, 0.9f, d);
        float[] max = RunAgainstReference(_backend, steps: 120, past: 50, heads: 4, kvHeads: 2, dim: 8, sinks: true,
            weight: Keep, seed: 7);
        Assert.True(max[0] < 2e-6f, $"max |d| {max[0]}");
    }

    [Fact]
    public void WeightsAreNotRenormalised()
    {
        // The same run measured against a reference that renormalises must differ: the weighted rows no longer sum to one.
        static float Keep(int d) => DistanceWeightedValues.KeepProbability(0.999f, 0.9f, d);
        float[] max = RunAgainstReference(_backend, steps: 12, past: 5, heads: 2, kvHeads: 2, dim: 4, sinks: true,
            weight: Keep, seed: 3, renormalisedReference: true);
        Assert.True(max[0] > 1e-2f, $"max |d| {max[0]}");
    }

    [Theory]
    [InlineData(0, 1f)]
    [InlineData(1, 0.901f)]
    [InlineData(2, 0.811f)]
    [InlineData(200, 0.001f)]
    public void KeepProbabilityIsOneMinusTheClampedRate(int distance, float expected)
    {
        Assert.Equal(expected, DistanceWeightedValues.KeepProbability(0.999f, 0.9f, distance), 1e-6f);
    }

    [Fact]
    public void SlotsAndDistancesFollowTheStepCounter()
    {
        using RingKvCache cache = new(layers: 1, kvHeads: 1, capacity: 3, headDim: 2);
        Assert.Equal((0, 1), (cache.WriteSlot, cache.AttendLength));
        cache.Advance();
        cache.Advance();
        Assert.Equal((2, 3), (cache.WriteSlot, cache.AttendLength));
        cache.Advance();
        Assert.Equal((0, 3), (cache.WriteSlot, cache.AttendLength));
        Assert.Equal([0, 2, 1], new[] { cache.Distance(0), cache.Distance(1), cache.Distance(2) });
        cache.Reset();
        Assert.Equal((0L, 1), (cache.Steps, cache.AttendLength));
    }

    [Fact]
    public void MoreThanOneQueryRowIsRefused()
    {
        using RingKvCache cache = new(layers: 1, kvHeads: 1, capacity: 3, headDim: 2);
        Tensor query = new(new TensorShape(1, 1, 2, 2), DType.F32);
        Assert.Throws<ArgumentException>(() => cache.Attend(_backend, AttentionLayer.Shared(1, 2), 0, query));
    }

    /// <summary>Runs <paramref name="steps"/> steps through a ring of <paramref name="past"/> + 1 slots and through a naive
    /// double-precision reference over the whole history, built per step as upstream does: columns <c>[sink, past keys oldest
    /// first, current]</c>, keep weights indexed by the column distance <c>K − 1 − j</c>, applied after the softmax. Returns the
    /// largest absolute difference over every step and head.</summary>
    internal static float[] RunAgainstReference(IBackend backend, int steps, int past, int heads, int kvHeads, int dim,
        bool sinks, Func<int, float>? weight, int seed, bool renormalisedReference = false)
    {
        Random random = new(seed);
        int capacity = past + 1;
        int group = heads / kvHeads;
        float[] sinkLogits = Enumerable.Range(0, heads).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        List<float[]> keys = [], values = [];
        AttentionLayer attention = new(new AttentionLayerConfig { Heads = heads, KvHeads = kvHeads, HeadDim = dim });
        using RingKvCache cache = new(layers: 1, kvHeads, capacity, dim);
        using DistanceWeightedValues? weighting = weight is null ? null : new DistanceWeightedValues(kvHeads, capacity, weight);
        using Tensor sinkTensor = Filled(sinkLogits, new TensorShape(heads));
        float scale = 1f / MathF.Sqrt(dim);
        float worst = 0f;
        for (int t = 0; t < steps; t++)
        {
            float[] q = Random(random, heads * dim, 2f), k = Random(random, kvHeads * dim, 2f), v = Random(random, kvHeads * dim, 1f);
            keys.Add(k);
            values.Add(v);
            using (Tensor kt = Filled(k, new TensorShape(1, kvHeads, 1, dim)))
            using (Tensor vt = Filled(v, new TensorShape(1, kvHeads, 1, dim)))
                cache.AppendKv(backend, 0, kt, vt);
            Tensor qt = Filled(q, new TensorShape(1, heads, 1, dim));
            using Tensor got = cache.Attend(backend, attention, 0, qt, sinks ? sinkTensor : null, weighting);
            float[] actual = got.AsReadOnlySpan<float>().ToArray();
            cache.Advance();

            int first = Math.Max(0, t - past);
            for (int h = 0; h < heads; h++)
            {
                int kvh = h / group;
                // Columns: the sink (when present), then the buffered keys oldest first, then the current key; K − Q = columns − 1.
                int columns = (t - first + 1) + (sinks ? 1 : 0);
                double[] logits = new double[columns];
                int c0 = sinks ? 1 : 0;
                if (sinks) logits[0] = sinkLogits[h];
                for (int s = first; s <= t; s++)
                {
                    double dot = 0;
                    for (int e = 0; e < dim; e++) dot += (double)q[(h * dim) + e] * keys[s][(kvh * dim) + e];
                    logits[c0 + s - first] = dot * scale;
                }
                double maxLogit = logits.Max(), sum = 0;
                double[] p = logits.Select(l => Math.Exp(l - maxLogit)).ToArray();
                foreach (double e in p) sum += e;
                double weightedSum = 0;
                for (int j = 0; j < columns; j++)
                {
                    p[j] /= sum;
                    // The column distance |q − (k − (K − Q))| with one query row is K − 1 − j: the time distance for a key.
                    int distance = columns - 1 - j;
                    if (weight is not null) p[j] *= weight(distance);
                    weightedSum += p[j];
                }
                for (int e = 0; e < dim; e++)
                {
                    double acc = 0;
                    for (int s = first; s <= t; s++) acc += p[c0 + s - first] * values[s][(kvh * dim) + e];
                    if (renormalisedReference) acc /= weightedSum;
                    worst = MathF.Max(worst, MathF.Abs((float)acc - actual[(h * dim) + e]));
                }
            }
        }
        return [worst];
    }

    private static Tensor Filled(float[] data, TensorShape shape)
    {
        Tensor t = new(shape, DType.F32);
        data.CopyTo(t.AsSpan<float>());
        return t;
    }

    private static float[] Random(Random random, int count, float range) =>
        Enumerable.Range(0, count).Select(_ => (float)((random.NextDouble() * 2 - 1) * range)).ToArray();
}
