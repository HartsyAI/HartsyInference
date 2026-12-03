using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>MovieRoll's device headroom on a 24 GB card (the RTX 4090's 24,082 MB), from the first 4090 run of 2026-12-03: the DiT's 54 F16 blocks and shared
/// weights are 15,558 MB, 22,504 MB are free after the shared weights, and the flat 6 GiB margin planned "prefix 54 of 54" for the default 864x480, 81 frame
/// clip, whose F32 KV cache alone is 14 GB: the first encode ran the card out of memory. The headroom now follows the clip; a clip the flat margin covered
/// keeps its plan.</summary>
public sealed class MovieRollMemoryPlanTests
{
    private const long Mb = 1L << 20;
    private const int Blocks = 54;
    private const int Hidden = 2048;
    private const int MlpDim = 8192;
    private const int Window = 5;
    /// <summary>The F16 DiT's 54 blocks (280 MB each) and its shared weights (438 MB): the 15,558 MB the run's plan line printed.</summary>
    private const long BlockBytes = 280 * Mb;
    private const long SharedBytes = 438 * Mb;
    /// <summary>What was already on the card (a live SwarmUI and the context): 24,082 − 438 − 1,140 = 22,504 MB free after the shared weights.</summary>
    private const long OtherBytes = 1140 * Mb;
    private const long CardBytes = 24082 * Mb;

    private static MovieRollMemoryPlan.Estimate PlanFor(int frames, int width, int height) =>
        MovieRollMemoryPlan.Plan(MovieRollRecipe.SamplerOptions((frames - 1) / 16), Window, Blocks, height / 16, width / 16, Hidden, MlpDim);

    [Theory]
    [InlineData(17, 480, 272)]
    [InlineData(33, 480, 272)]
    public void AClipTheFlatMarginCoveredKeepsTheFlatMargin(int frames, int width, int height)
    {
        MovieRollMemoryPlan.Estimate estimate = PlanFor(frames, width, height);

        Assert.Equal(6L << 30, estimate.HeadroomBytes);
        Assert.True(estimate.ActivationBytes + estimate.KvBytes + estimate.ConcatBytes + MovieRollMemoryPlan.SafetyBytes < estimate.HeadroomBytes,
            "the estimate is under the floor, so the floor decides");
    }

    [Fact]
    public void TheDefaultClipsEstimateIsItsCacheAndWindowArithmetic()
    {
        MovieRollMemoryPlan.Estimate estimate = PlanFor(81, 864, 480);

        // 54 x 30 latent tokens, 21 latent frames in five chunks (5, 4, 4, 4, 4): the first four are encoded, 17 frames.
        const long frameLayerBytes = 1620L * 2048 * 2 * 4;
        Assert.Equal(21, estimate.PeakWindowFrames);
        Assert.Equal(17, estimate.PeakCachedFrames);
        // Six whole-history blocks keep 17 frames; 48 sink-recent blocks keep the sink (5) and the last encoded chunk (4).
        Assert.Equal((6L * 17 + 48L * 9) * frameLayerBytes, estimate.KvBytes);
        Assert.InRange(estimate.KvBytes / Mb, 13_500, 13_520);
        Assert.Equal((17L + 21) * frameLayerBytes, estimate.ConcatBytes);
        // 21 frames of 1,620 tokens, 14 x hidden plus 2 x the MLP width per token in F32.
        Assert.Equal(21L * 1620 * (14L * 2048 + 2 * 8192) * 4, estimate.ActivationBytes);
        Assert.Equal(MovieRollMemoryPlan.SafetyBytes + estimate.ActivationBytes + estimate.KvBytes + estimate.ConcatBytes, estimate.HeadroomBytes);
        Assert.True(estimate.HeadroomBytes > CardBytes - SharedBytes - OtherBytes - 2_000 * Mb,
            "past what a 24 GB card has beside the shared weights and the window");
    }

    [Fact]
    public void TheDefaultClipOnA24GbCardNoLongerPlansEveryBlockResident()
    {
        // The flat margin: every block resident, which is what ran the first encode out of memory.
        Assert.Equal(Blocks, PrefixFor(headroomBytes: 6L << 30));

        int prefix = PrefixFor(PlanFor(81, 864, 480).HeadroomBytes);

        Assert.True(prefix < Blocks, $"{prefix} of {Blocks} blocks resident");
        long free = CardBytes - OtherBytes - SharedBytes;
        long window = StreamingWindowBytes();
        // Whatever stays resident leaves the headroom and the streaming window free.
        Assert.True(prefix * BlockBytes + PlanFor(81, 864, 480).HeadroomBytes + window <= free || prefix == 0,
            $"{prefix} resident blocks, the headroom and the window do not fit {free / Mb} MB");
    }

    [Theory]
    [InlineData(17, 480, 272)]
    [InlineData(33, 480, 272)]
    public void AClipTheFlatMarginCoveredStillPlansEveryBlockResidentOn24Gb(int frames, int width, int height) =>
        Assert.Equal(Blocks, PrefixFor(PlanFor(frames, width, height).HeadroomBytes));

    [Fact]
    public void AMidSizedClipStreamsOnlyTheBlocksItsCacheNeeds()
    {
        // 480x272 at 81 frames: the cache is 54 x 8 MB x ... about 4.7 GB, which the floor does not cover but a few blocks' memory does.
        MovieRollMemoryPlan.Estimate estimate = PlanFor(81, 480, 272);
        int prefix = PrefixFor(estimate.HeadroomBytes);

        Assert.True(estimate.HeadroomBytes > 6L << 30);
        Assert.InRange(prefix, 1, Blocks - 1);
    }

    private static long StreamingWindowBytes() => (BlockStreamingOptions.DefaultPrefetchAhead + 2) * BlockBytes;

    private static int PrefixFor(long headroomBytes)
    {
        FakeDevice device = new(CardBytes);
        device.Upload([device.Marker(OtherBytes)]);
        FakeDenoiser denoiser = new(device, Blocks, BlockBytes, SharedBytes);
        using BlockStreamingScope scope = BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = device.Backend,
            Denoiser = denoiser,
            ModelName = "MovieRoll",
            HeadroomBytes = headroomBytes,
            StreamingWindowBytes = StreamingWindow.Bytes(denoiser, BlockStreamingOptions.DefaultPrefetchAhead),
            Mode = LowVramMode.Auto,
        });
        return scope.ResidentPrefixBlocks;
    }

    private sealed class FakeDevice
    {
        private readonly long _capacity;
        private readonly Dictionary<Tensor, long> _sizes = new(ReferenceEqualityComparer.Instance);
        private readonly HashSet<Tensor> _onDevice = new(ReferenceEqualityComparer.Instance);

        public FakeDevice(long capacity)
        {
            _capacity = capacity;
            Cache = new FakeCache(this);
            Backend = DispatchProxy.Create<IBackend, FakeBackend>();
            ((FakeBackend)(object)Backend).Device = this;
        }

        public IBackend Backend { get; }

        public FakeCache Cache { get; }

        public long UsedBytes { get; private set; }

        public long FreeBytes => _capacity - UsedBytes;

        public long Capacity => _capacity;

        public Tensor Marker(long bytes)
        {
            Tensor marker = new(new TensorShape(1L), DType.F32);
            _sizes[marker] = bytes;
            return marker;
        }

        public void Upload(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights)
                if (_onDevice.Add(weight))
                    UsedBytes += _sizes[weight];
        }

        public void Free(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights)
                if (_onDevice.Remove(weight))
                    UsedBytes -= _sizes[weight];
        }
    }

    public class FakeBackend : DispatchProxy
    {
        internal object? Device { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            FakeDevice device = (FakeDevice)Device!;
            switch (targetMethod?.Name)
            {
                case "get_StreamingCache":
                    return device.Cache;
                case "FreeMemoryBytes":
                    return device.FreeBytes;
                case "GetVramInfo":
                    return (device.FreeBytes, device.Capacity);
                case "PreloadWeights":
                    device.Upload((IEnumerable<Tensor>)args![0]!);
                    return null;
                case "FreeWeights":
                    device.Free((IEnumerable<Tensor>)args![0]!);
                    return null;
                default:
                    return null;
            }
        }
    }

    private sealed class FakeCache(FakeDevice device) : IStreamingWeightCache
    {
        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            device.Upload(weights);
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights) => device.Free(weights);

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }
    }

    private sealed class FakeBlock(Tensor marker, long bytes) : IStreamingBlock
    {
        public long EstimatedWeightBytes => bytes;

        public IEnumerable<Tensor> EnumerateWeights() => [marker];
    }

    private sealed class FakeDenoiser : IStreamableDenoiser
    {
        private readonly FakeBlock[] _blocks;
        private readonly Tensor _shared;

        public FakeDenoiser(FakeDevice device, int blocks, long blockBytes, long sharedBytes)
        {
            _blocks = new FakeBlock[blocks];
            for (int i = 0; i < blocks; i++) _blocks[i] = new FakeBlock(device.Marker(blockBytes), blockBytes);
            _shared = device.Marker(sharedBytes);
        }

        public int BlockCount => _blocks.Length;

        public Action<int>? BeforeBlockForward { get; set; }

        public IStreamingBlock GetBlock(int idx) => _blocks[idx];

        public IEnumerable<Tensor> EnumerateSharedWeights() => [_shared];
    }
}
