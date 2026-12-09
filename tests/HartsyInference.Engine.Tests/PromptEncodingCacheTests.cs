using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>A repeated presentation must reuse its encoder states bit for bit, return copies the caller may dispose,
/// and keep the most recently used entries within both an entry count and a host-byte cap.</summary>
public sealed class PromptEncodingCacheTests
{
    /// <summary>12 floats (48 bytes) per result.</summary>
    private const long EntryBytes = 48;

    internal static MiniMaxH3TextEncoder.Result Encoded(float seed)
    {
        Tensor states = new Tensor(new TensorShape(3, 4), DType.F32);
        for (int i = 0; i < 12; i++)
        {
            states.AsSpan<float>()[i] = seed + i;
        }
        return new MiniMaxH3TextEncoder.Result { HiddenStates = states, TagRuns = [(0, 3, 7)] };
    }

    internal static PromptEncodingKey Key(string prompt) =>
        PromptEncodingKey.For(MiniMaxH3TextEncoding.Build(PromptEncodingKeyTests.FakeTokenizer, prompt), null, null, 0);

    [Fact]
    public void AHitIsBitIdenticalToTheStoredEncode()
    {
        PromptEncodingCache cache = new(4, 1 << 20);
        Assert.Null(cache.Get(Key("a red fox")));

        // Values whose bits a float round trip through arithmetic could disturb: -0, a NaN payload, a subnormal.
        MiniMaxH3TextEncoder.Result fresh = Encoded(1f);
        Span<float> values = fresh.HiddenStates.AsSpan<float>();
        values[0] = -0f;
        values[1] = BitConverter.Int32BitsToSingle(0x7FC0_1234);
        values[2] = float.Epsilon;
        cache.Put(Key("a red fox"), fresh);
        MiniMaxH3TextEncoder.Result? again = cache.Get(Key("a red fox"));

        Assert.NotNull(again);
        Assert.Equal(fresh.HiddenStates.AsReadOnlySpan<byte>().ToArray(), again!.HiddenStates.AsReadOnlySpan<byte>().ToArray());
        Assert.Equal(fresh.HiddenStates.Shape, again.HiddenStates.Shape);
        Assert.Equal(fresh.HiddenStates.DType, again.HiddenStates.DType);
        Assert.Equal(fresh.TagRuns, again.TagRuns);
        Assert.NotSame(fresh.HiddenStates, again.HiddenStates);
    }

    [Fact]
    public void DisposingAReturnedTensorLeavesTheEntryIntact()
    {
        PromptEncodingCache cache = new(4, 1 << 20);
        cache.Put(Key("p"), Encoded(2f));

        MiniMaxH3TextEncoder.Result first = cache.Get(Key("p"))!;
        first.HiddenStates.Dispose();
        MiniMaxH3TextEncoder.Result second = cache.Get(Key("p"))!;

        Assert.Equal(2f, second.HiddenStates.AsSpan<float>()[0]);
        second.HiddenStates.Dispose();
    }

    [Fact]
    public void PutKeepsItsOwnCopyAfterTheSourceIsDisposed()
    {
        PromptEncodingCache cache = new(4, 1 << 20);
        MiniMaxH3TextEncoder.Result source = Encoded(5f);
        cache.Put(Key("p"), source);
        source.HiddenStates.Dispose();

        MiniMaxH3TextEncoder.Result? hit = cache.Get(Key("p"));

        Assert.NotNull(hit);
        Assert.Equal(5f, hit!.HiddenStates.AsSpan<float>()[0]);
        hit.HiddenStates.Dispose();
    }

    [Fact]
    public void EvictsTheLeastRecentlyUsedEntryBeyondTheEntryCap()
    {
        PromptEncodingCache cache = new(2, 1 << 20);
        cache.Put(Key("a"), Encoded(1f));
        cache.Put(Key("b"), Encoded(2f));
        // A hit refreshes "a", so "b" is now the least recently used.
        cache.Get(Key("a"))!.HiddenStates.Dispose();
        cache.Put(Key("c"), Encoded(3f));

        Assert.Equal(2, cache.Count);
        Assert.Null(cache.Get(Key("b")));
        Assert.NotNull(cache.Get(Key("a")));
        Assert.NotNull(cache.Get(Key("c")));
    }

    [Fact]
    public void RePutReplacesTheEntryAndMakesItTheNewest()
    {
        PromptEncodingCache cache = new(2, 1 << 20);
        cache.Put(Key("a"), Encoded(1f));
        cache.Put(Key("b"), Encoded(2f));
        cache.Put(Key("a"), Encoded(3f));
        cache.Put(Key("c"), Encoded(4f));

        Assert.Equal(2, cache.Count);
        Assert.Null(cache.Get(Key("b")));
        Assert.Equal(3f, cache.Get(Key("a"))!.HiddenStates.AsSpan<float>()[0]);
        Assert.Equal(2 * EntryBytes, cache.Bytes);
    }

    [Fact]
    public void TheByteCapEvictsTheLeastRecentlyUsedEntries()
    {
        PromptEncodingCache cache = new(16, 2 * EntryBytes);
        cache.Put(Key("a"), Encoded(1f));
        cache.Put(Key("b"), Encoded(2f));
        cache.Put(Key("c"), Encoded(3f));

        Assert.Equal(2, cache.Count);
        Assert.True(cache.Bytes <= cache.MaxBytes);
        Assert.Null(cache.Get(Key("a")));
        Assert.NotNull(cache.Get(Key("b")));
        Assert.NotNull(cache.Get(Key("c")));
    }

    [Fact]
    public void AnEntryLargerThanTheByteCapIsRefusedWithoutFlushingTheOthers()
    {
        PromptEncodingCache cache = new(16, 2 * EntryBytes);
        cache.Put(Key("a"), Encoded(1f));
        cache.Put(Key("b"), Encoded(2f));

        // 100 bytes against a 96-byte cap.
        Tensor big = new Tensor(new TensorShape(5, 5), DType.F32);
        bool stored = cache.Put(Key("big"), new MiniMaxH3TextEncoder.Result { HiddenStates = big, TagRuns = [] });

        Assert.False(stored);
        Assert.Null(cache.Get(Key("big")));
        Assert.Equal(2, cache.Count);
        Assert.NotNull(cache.Get(Key("a")));
        Assert.NotNull(cache.Get(Key("b")));
    }
}
