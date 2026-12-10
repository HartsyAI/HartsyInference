using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>The blocks a streamed denoiser holds on the device at once, over several passes, against the window the placement reserves
/// (<see cref="StreamingWindow.Bytes"/>).</summary>
public sealed class BlockStreamingWindowPeakTests
{
    [Theory]
    [InlineData(25, 2)]
    [InlineData(21, 2)]
    [InlineData(10, 1)]
    [InlineData(6, 0)]
    public void ThePeakOverSeveralPassesStaysWithinTheReservedWindow(int blocks, int prefetchAhead)
    {
        LiveCountingCache cache = new();
        IStreamingBlock[] streamed = new IStreamingBlock[blocks];
        for (int i = 0; i < blocks; i++) streamed[i] = new MarkerBlock();
        using BlockStreamingController controller = new(cache, streamed, prefetchAhead, retainBehind: 0);

        controller.Prime();
        for (int pass = 0; pass < 3; pass++)
        {
            for (int b = 0; b < blocks; b++) controller.BeforeBlockForward(b);
        }

        Assert.Equal(prefetchAhead + 2, cache.PeakLiveBlocks);
    }

    [Fact]
    public void ThePreviousPassesTailIsEvictedWhenAPassStarts()
    {
        LiveCountingCache cache = new();
        IStreamingBlock[] streamed = new IStreamingBlock[8];
        for (int i = 0; i < streamed.Length; i++) streamed[i] = new MarkerBlock();
        using BlockStreamingController controller = new(cache, streamed, prefetchAhead: 2, retainBehind: 0);

        controller.Prime();
        for (int b = 0; b < streamed.Length; b++) controller.BeforeBlockForward(b);
        Assert.Equal(1, cache.LiveBlocks);

        controller.BeforeBlockForward(0);

        // Block 0 and the prefetch of block 2; the last block of the previous pass is gone.
        Assert.Equal(2, cache.LiveBlocks);
    }

    /// <summary>A block of one marker weight, so the cache can tell blocks apart.</summary>
    private sealed class MarkerBlock : IStreamingBlock
    {
        private readonly Tensor _marker = new(new TensorShape(1L), DType.F32);

        public long EstimatedWeightBytes => 1;

        public IEnumerable<Tensor> EnumerateWeights() => [_marker];
    }

    /// <summary>Counts the blocks uploaded and not yet evicted, and the most there were at once.</summary>
    private sealed class LiveCountingCache : IStreamingWeightCache
    {
        private readonly HashSet<Tensor> _live = [];

        public int LiveBlocks => _live.Count;

        public int PeakLiveBlocks { get; private set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights) _live.Add(weight);
            PeakLiveBlocks = Math.Max(PeakLiveBlocks, _live.Count);
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights) _live.Remove(weight);
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }
    }
}
