using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MovieRoll KV cache stored in F16 (CPU backend): half the bytes, the chunks kept apart and read through <see cref="MovieRollKvCache.GetHistory"/>,
/// the same bookkeeping (frame ranges, sink trim, replace, adopt, budget) as the F32 cache, and values past the F16 range saturating at 65504 instead of
/// becoming infinity. The F32 cache's own tests are <see cref="MovieRollKvCacheTests"/>.</summary>
public sealed class MovieRollKvCacheF16Tests
{
    private const int Heads = 2, HeadDim = 3, Height = 2, Width = 2, TokensPerFrame = Height * Width;

    private static Tensor Chunk(int frames, float value)
    {
        Tensor t = new(new TensorShape([1L, frames * TokensPerFrame, Heads, HeadDim]), DType.F32);
        t.AsSpan<float>().Fill(value);
        return t;
    }

    private static MovieRollKvCache Initialised(DType storage, long budget = long.MaxValue, params string[] layers)
    {
        MovieRollKvCache cache = new(new CpuBackend(), budget, storage);
        cache.Init(layers.Length == 0 ? ["block0"] : layers, Height, Width);
        return cache;
    }

    [Fact]
    public void AnF16CacheHoldsHalfTheBytesOfAnF32CacheForTheSameChunks()
    {
        using MovieRollKvCache narrow = Initialised(DType.F16);
        using MovieRollKvCache wide = Initialised(DType.F32);
        foreach (MovieRollKvCache cache in new[] { narrow, wide })
        {
            using Tensor k1 = Chunk(2, 1f);
            using Tensor v1 = Chunk(2, 1f);
            using Tensor k2 = Chunk(1, 2f);
            using Tensor v2 = Chunk(1, 2f);
            cache.Update("block0", k1, v1, 0, 2);
            cache.Update("block0", k2, v2, 2, 3);
        }

        Assert.Equal(DType.F16, narrow.StorageDType);
        Assert.Equal(wide.BytesHeld / 2, narrow.BytesHeld);
        Assert.Equal(3L * TokensPerFrame * Heads * HeadDim * 2 * sizeof(ushort), narrow.BytesHeld);
        // The per-frame arithmetic the planner uses: 1,620 tokens at hidden 2,048 is 26.5 MB in F32 and 13.3 MB in F16 per layer and frame.
        Assert.Equal(26_542_080, MovieRollKvCache.BytesPerFrame(1, 30, 54, 2048));
        Assert.Equal(13_271_040, MovieRollKvCache.BytesPerFrame(1, 30, 54, 2048, DType.F16));
        Assert.Equal(13_271_040, narrow.BytesPerFrameLayer(30, 54, 2048));
    }

    [Fact]
    public void TheChunksAreStoredApartInFrameOrderAndTheFrameRangesTrackThem()
    {
        using MovieRollKvCache cache = Initialised(DType.F16);
        using Tensor k1 = Chunk(2, 1.5f);
        using Tensor v1 = Chunk(2, -0.25f);
        using Tensor k2 = Chunk(1, 3f);
        using Tensor v2 = Chunk(1, 4f);
        cache.Update("block0", k1, v1, 0, 2);
        cache.Update("block0", k2, v2, 2, 3);

        KvHistory history = cache.GetHistory("block0")!.Value;
        Assert.Null(history.Keys);
        Assert.Equal(3L * TokensPerFrame, history.Tokens);
        Assert.Equal(2, history.KeyChunks!.Count);
        Assert.Equal(DType.F16, history.KeyChunks[0].DType);
        Assert.Equal(2L * TokensPerFrame, history.KeyChunks[0].Shape[1]);
        Assert.Equal((Half)1.5f, history.KeyChunks[0].AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)(-0.25f), history.ValueChunks![0].AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)3f, history.KeyChunks[1].AsReadOnlySpan<Half>()[0]);
        Assert.Equal(new[] { (0, 2), (2, 3) }, cache.FrameRanges("block0").ToArray());
        Assert.Throws<InvalidOperationException>(() => cache.Get("block0"));
        Assert.Null(Initialised(DType.F16).GetHistory("block0"));
    }

    [Fact]
    public void AValuePastTheF16RangeSaturatesInsteadOfBecomingInfinity()
    {
        using MovieRollKvCache cache = Initialised(DType.F16);
        using Tensor keys = Chunk(1, 1e6f);
        using Tensor values = Chunk(1, -7e4f);
        keys.AsSpan<float>()[1] = 65504f;
        keys.AsSpan<float>()[2] = 65519f;   // rounds to 65504 in F16, past it is infinity unless clamped
        keys.AsSpan<float>()[3] = 0.1f;
        cache.Update("block0", keys, values, 0, 1);

        ReadOnlySpan<Half> k = cache.GetHistory("block0")!.Value.KeyChunks![0].AsReadOnlySpan<Half>();
        ReadOnlySpan<Half> v = cache.GetHistory("block0")!.Value.ValueChunks![0].AsReadOnlySpan<Half>();
        Assert.Equal((Half)65504f, k[0]);
        Assert.Equal((Half)65504f, k[1]);
        Assert.Equal((Half)65504f, k[2]);
        Assert.Equal((Half)0.1f, k[3]);
        Assert.Equal((Half)(-65504f), v[0]);
        foreach (Half h in k) Assert.True(Half.IsFinite(h));
        foreach (Half h in v) Assert.True(Half.IsFinite(h));
    }

    [Fact]
    public void TrimToSinkKeepsTheSinkChunksOnly()
    {
        using MovieRollKvCache cache = Initialised(DType.F16);
        for (int c = 0; c < 3; c++)
        {
            using Tensor k = Chunk(1, c + 1f);
            using Tensor v = Chunk(1, 10f * (c + 1));
            cache.Update("block0", k, v, c, c + 1);
        }
        long before = cache.BytesHeld;

        cache.TrimToSink("block0", 1);

        KvHistory history = cache.GetHistory("block0")!.Value;
        Assert.Single(history.KeyChunks!);
        Assert.Equal((Half)1f, history.KeyChunks![0].AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)10f, history.ValueChunks![0].AsReadOnlySpan<Half>()[0]);
        Assert.Equal(before / 3, cache.BytesHeld);
        Assert.Equal(new[] { (0, 1) }, cache.FrameRanges("block0").ToArray());

        cache.TrimToSink("block0", 0);
        Assert.Null(cache.GetHistory("block0"));
        Assert.Equal(0, cache.BytesHeld);
    }

    [Fact]
    public void ReplaceAndAdoptSplitTheArraysAtTheFrameRanges()
    {
        using MovieRollKvCache cache = Initialised(DType.F16);
        Tensor keys = new(new TensorShape([1L, 3 * TokensPerFrame, Heads, HeadDim]), DType.F32);
        Tensor values = new(keys.Shape, DType.F32);
        Span<float> k = keys.AsSpan<float>(), v = values.AsSpan<float>();
        int perFrame = TokensPerFrame * Heads * HeadDim;
        for (int i = 0; i < k.Length; i++)
        {
            k[i] = i / perFrame + 1f;   // frame 0 holds 1, frame 1 holds 2, frame 2 holds 3
            v[i] = -(i / perFrame + 1f);
        }

        cache.ReplaceLayer("block0", keys, values, [(0, 1), (1, 3)]);

        KvHistory replaced = cache.GetHistory("block0")!.Value;
        Assert.Equal(2, replaced.KeyChunks!.Count);
        Assert.Equal(TokensPerFrame, replaced.KeyChunks[0].Shape[1]);
        Assert.Equal(2 * TokensPerFrame, replaced.KeyChunks[1].Shape[1]);
        Assert.Equal((Half)1f, replaced.KeyChunks[0].AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)2f, replaced.KeyChunks[1].AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)3f, replaced.KeyChunks![1].AsReadOnlySpan<Half>()[perFrame]);
        Assert.Equal((Half)(-3f), replaced.ValueChunks![1].AsReadOnlySpan<Half>()[perFrame]);
        Assert.Equal(new[] { (0, 1), (1, 3) }, cache.FrameRanges("block0").ToArray());
        // The caller keeps its arrays on a replace.
        Assert.Equal(1f, keys.AsReadOnlySpan<float>()[0]);

        // An adopt takes them over: the same chunks, one range, the arrays released by the cache.
        using MovieRollKvCache adopting = Initialised(DType.F16);
        adopting.AdoptLayer("block0", keys, values, [(0, 3)]);
        Assert.Single(adopting.GetHistory("block0")!.Value.KeyChunks!);
        Assert.Equal((Half)3f, adopting.GetHistory("block0")!.Value.KeyChunks![0].AsReadOnlySpan<Half>()[2 * perFrame]);
        Assert.Equal(3L * TokensPerFrame * Heads * HeadDim * 2 * sizeof(ushort), adopting.BytesHeld);
    }

    [Fact]
    public void TheBudgetCountsTheStoredBytesAndARefusedWriteLeavesTheCacheAsItWas()
    {
        long oneChunk = 1L * TokensPerFrame * Heads * HeadDim * 2 * sizeof(ushort);
        using MovieRollKvCache cache = Initialised(DType.F16, budget: 2 * oneChunk);
        using Tensor k = Chunk(1, 1f);
        using Tensor v = Chunk(1, 1f);
        cache.Update("block0", k, v, 0, 1);
        cache.Update("block0", k, v, 1, 2);

        Assert.Throws<InvalidOperationException>(() => cache.Update("block0", k, v, 2, 3));

        Assert.Equal(2 * oneChunk, cache.BytesHeld);
        Assert.Equal(new[] { (0, 1), (1, 2) }, cache.FrameRanges("block0").ToArray());
    }

    [Fact]
    public void AnF16CacheRefusesInputsThatAreNotF32AndAStorageOtherThanF32OrF16()
    {
        using MovieRollKvCache cache = Initialised(DType.F16);
        using Tensor half = new(new TensorShape([1L, TokensPerFrame, Heads, HeadDim]), DType.F16);

        Assert.Throws<ArgumentException>(() => cache.Update("block0", half, half, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new MovieRollKvCache(new CpuBackend(), long.MaxValue, DType.BF16));
    }
}
