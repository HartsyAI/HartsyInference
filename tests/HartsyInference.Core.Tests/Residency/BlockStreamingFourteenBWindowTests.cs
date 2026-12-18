using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>The 14B PixVid plan at 480p on the controller, with its block sizes: 40 blocks of 670 MB, the first 15 resident and the last 25
/// streamed with a prefetch of 2. The plan's log reads "window if streamed 2681 MB"; the streamed blocks' live bytes must stay inside it on
/// every block of every step, and drop to zero once the streamed set is evicted.</summary>
/// <remarks>This checks the controller's own release, counted in the bytes the cache holds. The CUDA pool's retained bytes are not visible
/// here: they need a GPU run, and the per-step trim (<c>BlockStreamingScope.EndStep</c>) is what returns them.</remarks>
public sealed class BlockStreamingFourteenBWindowTests
{
    private const int TotalBlocks = 40, ResidentBlocks = 15, PrefetchAhead = 2, Steps = 3;
    private const long BlockBytes = 670L << 20;

    [Fact]
    public void TheStreamedBlocksLiveBytesStayInsideTheWindowAcrossEverySteps()
    {
        MarkerBlock[] blocks = [.. Enumerable.Range(0, TotalBlocks).Select(_ => new MarkerBlock(BlockBytes))];
        IStreamingBlock[] streamed = blocks[ResidentBlocks..];
        ByteCountingCache cache = new(blocks);
        long window = StreamingWindow.Bytes(new FixedDenoiser(blocks), PrefetchAhead);

        Assert.Equal(TotalBlocks - ResidentBlocks, streamed.Length);
        Assert.Equal(4 * BlockBytes, window);

        using BlockStreamingController controller = new(cache, streamed, PrefetchAhead, retainBehind: 0);
        controller.Prime();
        for (int step = 0; step < Steps; step++)
        {
            for (int b = 0; b < streamed.Length; b++)
            {
                controller.BeforeBlockForward(b);
                Assert.True(cache.LiveBytes <= window, $"step {step}, block {b}: {cache.LiveBytes} bytes live, window {window}");
            }
        }

        Assert.True(cache.PeakLiveBytes <= window, $"peak {cache.PeakLiveBytes} bytes, window {window}");
        Assert.Equal((PrefetchAhead + 2) * BlockBytes, cache.PeakLiveBytes);

        controller.EvictAll();
        Assert.Equal(0, cache.LiveBytes);
    }

    /// <summary>A block of one marker weight, so the cache can tell the blocks apart and knows each one's bytes.</summary>
    private sealed class MarkerBlock(long bytes) : IStreamingBlock
    {
        private readonly Tensor _marker = new(new TensorShape(1L), DType.F32);

        public long EstimatedWeightBytes => bytes;

        public Tensor Marker => _marker;

        public IEnumerable<Tensor> EnumerateWeights() => [_marker];
    }

    /// <summary>A denoiser of the given blocks with no shared weights.</summary>
    private sealed class FixedDenoiser(IStreamingBlock[] blocks) : IStreamableDenoiser
    {
        public int BlockCount => blocks.Length;

        public IStreamingBlock GetBlock(int idx) => blocks[idx];

        public IEnumerable<Tensor> EnumerateSharedWeights() => [];

        public Action<int>? BeforeBlockForward { get; set; }
    }

    /// <summary>Counts the bytes of the blocks uploaded and not yet evicted, and the most there were at once.</summary>
    private sealed class ByteCountingCache(MarkerBlock[] blocks) : IStreamingWeightCache
    {
        private readonly Dictionary<Tensor, long> _bytes = blocks.ToDictionary(block => block.Marker, block => block.EstimatedWeightBytes);
        private readonly HashSet<Tensor> _live = [];

        public long LiveBytes { get; private set; }

        public long PeakLiveBytes { get; private set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights)
            {
                if (!_live.Add(weight)) continue;
                LiveBytes += _bytes[weight];
            }
            PeakLiveBytes = Math.Max(PeakLiveBytes, LiveBytes);
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights)
            {
                if (!_live.Remove(weight)) continue;
                LiveBytes -= _bytes[weight];
            }
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }
    }
}
