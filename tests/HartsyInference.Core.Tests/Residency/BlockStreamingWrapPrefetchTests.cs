using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>The wrapped prefetch of <see cref="BlockStreamingController"/>: a loop that runs the same blocks forward after forward brings the
/// next forward's first blocks in behind the last ones of the current forward, without holding more blocks than the unwrapped window.</summary>
public sealed class BlockStreamingWrapPrefetchTests : IDisposable
{
    private const int Blocks = 8, PrefetchAhead = 2;
    private readonly OneTensorBlock[] _blocks = Enumerable.Range(0, Blocks).Select(_ => new OneTensorBlock()).ToArray();

    public void Dispose()
    {
        foreach (OneTensorBlock block in _blocks) block.Weight.Dispose();
    }

    [Fact]
    public void WrappedTheNextForwardStartsOnBlocksAlreadyUploading()
    {
        TrackingCache cache = new(_blocks);
        using BlockStreamingController controller = new(cache, _blocks, PrefetchAhead, retainBehind: 0, backend: null, wrapPrefetch: true);
        controller.Prime();
        Forward(controller);
        int loadsAfterFirstForward = cache.Loads.Count;

        // The tail of the first forward began the uploads of blocks 0 and 1 again.
        Assert.Equal([0, 1], cache.Loads.Skip(loadsAfterFirstForward - 2));
        cache.LoadsInsideCall.Clear();
        controller.BeforeBlockForward(0);
        controller.BeforeBlockForward(1);

        // Neither call had to begin its own block's upload: each only prefetched ahead.
        Assert.Equal([2, 3], cache.LoadsInsideCall);
    }

    [Fact]
    public void UnwrappedTheNextForwardStartsCold()
    {
        TrackingCache cache = new(_blocks);
        using BlockStreamingController controller = new(cache, _blocks, PrefetchAhead);
        controller.Prime();
        Forward(controller);
        cache.LoadsInsideCall.Clear();

        controller.BeforeBlockForward(0);
        controller.BeforeBlockForward(1);

        // Blocks 0 and 1 are uploaded by their own calls, each waited on at once.
        Assert.Equal([0, 2, 1, 3], cache.LoadsInsideCall);
    }

    [Fact]
    public void WrappedNeverHoldsMoreThanTheWindowAndReleasesEverythingItLoaded()
    {
        TrackingCache cache = new(_blocks);
        using BlockStreamingController controller = new(cache, _blocks, PrefetchAhead, retainBehind: 0, backend: null, wrapPrefetch: true);
        controller.Prime();
        for (int forward = 0; forward < 4; forward++)
            Forward(controller);

        Assert.True(cache.PeakHeld <= PrefetchAhead + 2, $"held {cache.PeakHeld} blocks at once; the window is {PrefetchAhead + 2}");
        controller.EvictAll();
        Assert.Equal(0, cache.Held);
        Assert.Equal(cache.Loads.Count, cache.Releases);
    }

    [Fact]
    public void TooFewBlocksForADistinctWrappedWindowRunsUnwrapped()
    {
        OneTensorBlock[] few = _blocks[..(PrefetchAhead + 2)];
        TrackingCache wrapped = new(few), plain = new(few);
        using BlockStreamingController a = new(wrapped, few, PrefetchAhead, retainBehind: 0, backend: null, wrapPrefetch: true);
        using BlockStreamingController b = new(plain, few, PrefetchAhead);
        for (int forward = 0; forward < 2; forward++)
        {
            for (int i = 0; i < few.Length; i++)
            {
                a.BeforeBlockForward(i);
                b.BeforeBlockForward(i);
            }
        }

        Assert.Equal(plain.Loads, wrapped.Loads);
        Assert.Equal(plain.Releases, wrapped.Releases);
    }

    private void Forward(BlockStreamingController controller)
    {
        for (int i = 0; i < _blocks.Length; i++)
            controller.BeforeBlockForward(i);
    }

    private sealed class OneTensorBlock : IStreamingBlock
    {
        public Tensor Weight { get; } = new(new TensorShape(1), DType.F32);

        public long EstimatedWeightBytes => sizeof(float);

        public IEnumerable<Tensor> EnumerateWeights() => [Weight];
    }

    /// <summary>An upload cache that completes at once and records which block each upload and eviction was for.</summary>
    private sealed class TrackingCache(OneTensorBlock[] blocks) : IStreamingWeightCache
    {
        private readonly HashSet<int> _held = [];

        /// <summary>The block index of every upload begun, in order.</summary>
        public List<int> Loads { get; } = [];

        /// <summary>The same, since the list was last cleared.</summary>
        public List<int> LoadsInsideCall { get; } = [];

        public int Releases { get; private set; }

        public int Held => _held.Count;

        public int PeakHeld { get; private set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            int index = IndexOf(weights);
            Loads.Add(index);
            LoadsInsideCall.Add(index);
            _held.Add(index);
            PeakHeld = Math.Max(PeakHeld, _held.Count);
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
            Releases++;
            _held.Remove(IndexOf(weights));
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }

        private int IndexOf(IEnumerable<Tensor> weights)
        {
            Tensor weight = weights.Single();
            return Array.FindIndex(blocks, block => ReferenceEquals(block.Weight, weight));
        }
    }
}
