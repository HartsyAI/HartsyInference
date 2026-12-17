using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Transformer;

/// <summary>A cache that keeps no keys or values (<see cref="NoKvCache"/>) serves one read that is never continued: the attention layer
/// attends over the call's own keys and values and appends nothing, and the answer is the one a cache that stores them gives.</summary>
public sealed class NoKvCacheTests
{
    private const int Heads = 4, KvHeads = 2, HeadDim = 8, Rows = 9;

    private static Tensor Filled(TensorShape shape, int seed)
    {
        Tensor tensor = new(shape, DType.F32);
        Random random = new(seed);
        Span<float> data = tensor.AsSpan<float>();
        for (int i = 0; i < data.Length; i++) data[i] = (float)(random.NextDouble() * 2.0 - 1.0);
        return tensor;
    }

    private static float[] Attend(IAttentionKvSource? source, bool bidirectional)
    {
        using CpuBackend backend = new();
        AttentionLayer layer = new(new AttentionLayerConfig { Heads = Heads, KvHeads = KvHeads, HeadDim = HeadDim });
        using Tensor q = Filled(new TensorShape(1, Heads, Rows, HeadDim), 1);
        using Tensor k = Filled(new TensorShape(1, KvHeads, Rows, HeadDim), 2);
        using Tensor v = Filled(new TensorShape(1, KvHeads, Rows, HeadDim), 3);
        using Tensor output = layer.AttendOverKvHeadMajor(backend, q, k, v, source, 0, 0,
            new KvAttentionCall { KvLength = Rows, QueryOffset = 0, Bidirectional = bidirectional }, OperandOwnership.None);
        return output.AsReadOnlySpan<float>().ToArray();
    }

    [Fact]
    public void AReadOverACacheThatKeepsNothing_GivesTheAnswerOfOneThatStoresTheKeys()
    {
        using KvCache stored = new(1, 1, KvHeads, HeadDim);
        using NoKvCache none = new(1);
        float[] kept = Attend(stored, bidirectional: true);
        float[] discarded = Attend(none, bidirectional: true);
        float[] withoutSource = Attend(null, bidirectional: true);

        Assert.Equal(kept, discarded);
        Assert.Equal(kept, withoutSource);
        // The stored cache holds the rows the read appended; the other holds none and was not asked to take any.
        Assert.Equal(Rows, stored.KeyPrefix(0).Shape[2]);
    }

    [Fact]
    public void AMaskedReadOverACacheThatKeepsNothing_IsAlsoTheSameAsOneThatStoresTheKeys()
    {
        using KvCache stored = new(1, 1, KvHeads, HeadDim);
        using NoKvCache none = new(1);
        Assert.Equal(Attend(stored, bidirectional: false), Attend(none, bidirectional: false));
    }

    [Fact]
    public void ACacheThatKeepsNothing_CountsTokensButStoresAndReturnsNone()
    {
        using NoKvCache cache = new(3);
        using Tensor rows = new(new TensorShape(1, KvHeads, 2, HeadDim), DType.F32);
        using CpuBackend backend = new();

        Assert.False(cache.RetainsKv);
        Assert.Equal(3, cache.NumLayers);
        Assert.Equal(0, cache.CurrentLength);
        cache.AdvanceLength(5);
        Assert.Equal(5, cache.CurrentLength);
        Assert.Throws<NotSupportedException>(() => cache.AppendStep(backend, 0, rows, rows));
        Assert.Throws<InvalidOperationException>(() => cache.KeyPrefix(0));
        Assert.Throws<InvalidOperationException>(() => cache.ValuePrefix(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.AdvanceLength(-1));
        cache.Reset();
        Assert.Equal(0, cache.CurrentLength);
        Assert.Throws<ArgumentOutOfRangeException>(() => new NoKvCache(0));
    }

    [Fact]
    public void EveryOtherCache_StillRetainsItsKeys()
    {
        using KvCache stored = new(1, 1, KvHeads, HeadDim);
        using FixedKvCache fixedCache = new(1, 1, KvHeads, HeadDim, 16, DType.F32);
        Assert.True(((IAttentionKvSource)stored).RetainsKv);
        Assert.True(((IAttentionKvSource)fixedCache).RetainsKv);
    }

    [Fact]
    public void ALayerThatReadsADonorsKeys_CannotReadThemFromACacheThatKeepsNone()
    {
        using CpuBackend backend = new();
        AttentionLayer layer = new(new AttentionLayerConfig { Heads = Heads, KvHeads = KvHeads, HeadDim = HeadDim });
        using NoKvCache none = new(2);
        using Tensor q = Filled(new TensorShape(1, Heads, Rows, HeadDim), 1);
        Assert.Throws<ArgumentException>(() => layer.AttendOverKvHeadMajor(backend, q, null, null, none, 1, 0,
            new KvAttentionCall { KvLength = Rows, Bidirectional = true }, OperandOwnership.None));
    }
}
