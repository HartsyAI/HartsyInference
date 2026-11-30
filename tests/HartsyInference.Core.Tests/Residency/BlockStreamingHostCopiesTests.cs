using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

public sealed class BlockStreamingHostCopiesTests
{
    [Fact]
    public void EvictAll_DrainsTheUploadStream_BeforeReleasingHostCopies()
    {
        RecordingCache cache = new();
        BlockStreamingController controller = new(cache, new IStreamingBlock[] { new EmptyBlock() }, prefetchAhead: 0, retainBehind: 0);

        controller.EvictAll();

        Assert.Equal(new[] { "drain", "release-host-copies" }, cache.Calls);
    }

    [Fact]
    public void Constructor_SetsTheHostCopyCapFromTheKnob()
    {
        RecordingCache cache = new();

        _ = new BlockStreamingController(cache, new IStreamingBlock[] { new EmptyBlock() });

        Assert.Equal(EngineKnobs.StreamHostCopyMb.Value << 20, cache.HostCopyCapBytes);
    }

    [Fact]
    public void HostCopyCapBytesForMb_ConvertsMegabytesToBytes()
    {
        Assert.Equal(0L, BlockStreamingController.HostCopyCapBytesForMb(0));
        Assert.Equal(3L << 20, BlockStreamingController.HostCopyCapBytesForMb(3));
    }

    private sealed class EmptyBlock : IStreamingBlock
    {
        public long EstimatedWeightBytes => 0;

        public IEnumerable<Tensor> EnumerateWeights() => [];
    }

    private sealed class RecordingCache : IStreamingWeightCache
    {
        public List<string> Calls { get; } = [];

        public long HostCopyCapBytes { get; set; }

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights) => StreamingUploadToken.Empty;

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool() => Calls.Add("drain");

        public void ReleaseHostCopies() => Calls.Add("release-host-copies");
    }
}
