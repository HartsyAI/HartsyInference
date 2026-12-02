using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>The automatic placement on a 24 GB card: resident blocks that do not fit beside the headroom stream, and a set that fits stays resident.</summary>
/// <remarks>The headroom is built as the FastFrames pipeline builds it: the activation allowance (1 GiB) plus the streaming window at the default
/// prefetch depth. The blocks are 700 MB each, 40 of them, which is the size of a 14B DiT's blocks.</remarks>
public sealed class StreamingPlacementDecisionTests
{
    private const long Mb = 1L << 20;
    private const long ActivationAllowanceBytes = 1L << 30;
    private const long BlockBytes = 700 * Mb;
    private const int BlockCount = 40;

    [Fact]
    public void ResidentBlocksThatDoNotFitBesideTheHeadroomStreamOnA24GbCard()
    {
        // 24082 MB of card, 183 MB of it in use before the placement.
        using BlockStreamingScope scope = OpenScope(freeBytes: 23899 * Mb, blocks: BlockCount, blockBytes: BlockBytes);

        Assert.True(scope.StreamedBlocks > 0, "a model that does not fit resident must stream");
        Assert.True(scope.ResidentPrefixBlocks < BlockCount);
    }

    [Fact]
    public void TheResidentPrefixPlusHeadroomNeverExceedsTheFreeMemory()
    {
        long free = 23899 * Mb;
        using BlockStreamingScope scope = OpenScope(free, BlockCount, BlockBytes);
        long headroom = ActivationAllowanceBytes + WindowBytes(BlockCount);

        Assert.True((long)scope.ResidentPrefixBlocks * BlockBytes + headroom <= free,
            "the prefix is sized so the resident bytes and the headroom together fit the free memory the placement measured");
    }

    [Fact]
    public void AModelThatFitsWithItsHeadroomStaysResident()
    {
        // 10 blocks, 7000 MB, under 23899 MB free beside a 3.8 GB headroom.
        using BlockStreamingScope scope = OpenScope(freeBytes: 23899 * Mb, blocks: 10, blockBytes: BlockBytes);

        Assert.False(scope.Streaming);
        Assert.Equal(10, scope.ResidentPrefixBlocks);
        Assert.Equal(0, scope.StreamedBlocks);
    }

    [Fact]
    public void AModelThatFitsExactlyWithHeadroomStaysResidentAndOneByteLessStreams()
    {
        long headroom = ActivationAllowanceBytes + WindowBytes(10);
        long exactFree = 10 * BlockBytes + headroom;

        using BlockStreamingScope fits = OpenScope(exactFree, 10, BlockBytes);
        Assert.Equal(10, fits.ResidentPrefixBlocks);

        using BlockStreamingScope short1 = OpenScope(exactFree - 1, 10, BlockBytes);
        Assert.True(short1.StreamedBlocks > 0, "one byte short of the headroom must stream a block");
    }

    /// <summary>A caller that passes the window apart from its headroom is charged for it only when a block streams: a model that fits
    /// beside its activations stays resident on a card that has no room for a window it would never open.</summary>
    [Fact]
    public void AWindowPassedApartIsNotChargedToAModelThatFitsBesideItsActivations()
    {
        long free = 10 * BlockBytes + ActivationAllowanceBytes;

        using BlockStreamingScope apart = OpenScope(free, 10, BlockBytes, windowInHeadroom: false);
        Assert.Equal(10, apart.ResidentPrefixBlocks);
        Assert.False(apart.Streaming);

        using BlockStreamingScope folded = OpenScope(free, 10, BlockBytes);
        Assert.True(folded.StreamedBlocks > 0, "the same card streams when the window is part of the headroom");
    }

    [Fact]
    public void AWindowPassedApartIsStillKeptFreeOnceABlockStreams()
    {
        long free = 10 * BlockBytes + ActivationAllowanceBytes - 1;

        using BlockStreamingScope apart = OpenScope(free, 10, BlockBytes, windowInHeadroom: false);
        Assert.True(apart.StreamedBlocks > 0, "one byte short of fitting resident must stream");
        Assert.True((long)apart.ResidentPrefixBlocks * BlockBytes + ActivationAllowanceBytes + WindowBytes(10) <= free,
            "the prefix leaves the activations and the window free");

        using BlockStreamingScope folded = OpenScope(free, 10, BlockBytes);
        Assert.Equal(folded.ResidentPrefixBlocks, apart.ResidentPrefixBlocks);
    }

    /// <summary>The window the placement reserves: <c>DefaultPrefetchAhead + 2</c> blocks of the widest size.</summary>
    private static long WindowBytes(int blocks)
    {
        // Mirrors the placement's own call; the blocks in these fixtures are uniform.
        return (BlockStreamingOptions.DefaultPrefetchAhead + 2) * BlockBytes;
    }

    private static BlockStreamingScope OpenScope(long freeBytes, int blocks, long blockBytes, bool windowInHeadroom = true)
    {
        IStreamableDenoiser denoiser = DispatchProxy.Create<IStreamableDenoiser, FakeDenoiser>();
        ((FakeDenoiser)(object)denoiser).BlockCount = blocks;
        ((FakeDenoiser)(object)denoiser).BlockBytes = blockBytes;

        FakeStreamingCache cache = new();
        IBackend backend = DispatchProxy.Create<IBackend, FakeBackend>();
        ((FakeBackend)(object)backend).Cache = cache;
        ((FakeBackend)(object)backend).FreeBytes = freeBytes;

        long window = StreamingWindow.Bytes(denoiser, BlockStreamingOptions.DefaultPrefetchAhead);
        return BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = backend,
            Denoiser = denoiser,
            ModelName = "fastframes-l-placement-test",
            HeadroomBytes = windowInHeadroom ? ActivationAllowanceBytes + window : ActivationAllowanceBytes,
            StreamingWindowBytes = windowInHeadroom ? 0 : window,
            Mode = LowVramMode.Auto,
        });
    }

    public class FakeDenoiser : DispatchProxy
    {
        public int BlockCount { get; set; }
        public long BlockBytes { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_BlockCount":
                    return BlockCount;
                case "GetBlock":
                    IStreamingBlock block = DispatchProxy.Create<IStreamingBlock, FakeBlock>();
                    ((FakeBlock)(object)block).Bytes = BlockBytes;
                    return block;
                case "EnumerateSharedWeights":
                    return Array.Empty<Tensor>();
                default:
                    return null;
            }
        }
    }

    public class FakeBlock : DispatchProxy
    {
        public long Bytes { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_EstimatedWeightBytes" => Bytes,
            "EnumerateWeights" => Array.Empty<Tensor>(),
            _ => null,
        };
    }

    public class FakeBackend : DispatchProxy
    {
        public IStreamingWeightCache? Cache { get; set; }
        public long FreeBytes { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_StreamingCache" => Cache,
            "FreeMemoryBytes" => FreeBytes,
            _ => null,
        };
    }

    /// <summary>A cache whose uploads complete at once: the placement under test decides what is resident, not how a copy runs.</summary>
    private sealed class FakeStreamingCache : IStreamingWeightCache
    {
        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights) => new(1, this);

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }
    }
}
