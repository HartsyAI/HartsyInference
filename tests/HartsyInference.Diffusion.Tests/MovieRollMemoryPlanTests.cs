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

    private static MovieRollMemoryPlan.Estimate PlanFor(int frames, int width, int height, DType storage) =>
        MovieRollMemoryPlan.Plan(MovieRollRecipe.SamplerOptions((frames - 1) / 16), Window, Blocks, height / 16, width / 16, Hidden, MlpDim, storage);

    /// <summary>Auto's choice on a card: the sizes of the 24,082 MB card's plan lines (22,504 MB free after the 438 MB of shared weights) and the DiT's 54 blocks.</summary>
    private static DType Choose(int frames, int width, int height, long freeAfterOthersBytes, string? setting = null) =>
        MovieRollMemoryPlan.ChooseKvStorage(setting, PlanFor(frames, width, height), freeAfterOthersBytes > 0 ? freeAfterOthersBytes - SharedBytes : 0, BlockBytes, Blocks);

    [Fact]
    public void AutoKeepsF32ForEveryClipTheFlatMarginCoveredOnAnyCard()
    {
        foreach (long free in new[] { 10_000 * Mb, 22_942 * Mb, 70_000 * Mb })
        {
            Assert.Equal(DType.F32, Choose(17, 480, 272, free));
            Assert.Equal(DType.F32, Choose(33, 480, 272, free));
        }
        // The chosen plan on the 24 GB card is the one the flat margin gave: headroom 6,144 MB, 54 of 54 resident.
        Assert.Equal(6144 * Mb, PlanFor(17, 480, 272).HeadroomBytes);
        Assert.Equal(6144 * Mb, PlanFor(33, 480, 272).HeadroomBytes);
    }

    [Fact]
    public void AutoNarrowsTheCacheOnlyToFitWhenTheF32HeadroomAloneDoesNotFitTheCard()
    {
        long card24 = 22_942 * Mb;   // the 24,082 MB card with the live SwarmUI's 1,140 MB on it, before the shared weights are placed
        // 81 frames at 864x480: F32 headroom 21,350 MiB against 22,504 MiB free after shared: 1,154 MiB spendable, nothing resident, every block streamed: F32 (measured faster than F16).
        Assert.Equal(DType.F32, Choose(81, 864, 480, card24));
        // The same card with 1.5 GB more taken (ComfyUI idle, a second Swarm model): 346 MiB short of the headroom alone: F16, to fit.
        Assert.Equal(DType.F16, Choose(81, 864, 480, card24 - 1_500 * Mb));
        // 81 frames at 480x272 needs 7,423 MiB beside the DiT: the F32 plan keeps 49 of 54 blocks resident here, so the cache stays F32 (F16 widens on every read and ran slower).
        Assert.Equal(DType.F32, Choose(81, 480, 272, card24));
        // A card that holds the whole DiT beside the F32 headroom (the 864x480 clip needs 15,558 MB plus 21,350 MiB) keeps F32, and so does any card the headroom fits.
        Assert.Equal(DType.F32, Choose(81, 864, 480, 48_000 * Mb));
        // A backend that reports no device memory (the CPU backend) keeps F32.
        Assert.Equal(DType.F32, Choose(81, 864, 480, 0));
        // The knob forces either way, whatever the card.
        Assert.Equal(DType.F32, Choose(81, 864, 480, card24, "f32"));
        Assert.Equal(DType.F16, Choose(17, 480, 272, 70_000 * Mb, "F16"));
        Assert.Equal(DType.F32, Choose(81, 864, 480, card24, "auto"));
        Assert.Equal(DType.F16, Choose(81, 864, 480, card24, "f16"));
    }

    [Fact]
    public void TheMeasuredRunsKeepTheirTypes()
    {
        // The 4090 runs of 2026-12-03 (block 288 MB, shared 632 MB, free after shared 22,081 MB and 22,516 MB; DiT 54 blocks).
        long block = 288 * Mb;
        // 81 frames at 480x272: headroom 7,423 MiB; the F32 plan kept 46 of 54 blocks resident: stays F32 (46 x 3 = 138 >= 54 x 2 = 108).
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 480, 272), 22_081 * Mb, block, 54));
        // 81 frames at 864x480 (prefix 0 with F32, ran in 354.4 s against F16's 384.1 s) at the measured free after shared of 22,074 MB: 724 MiB spendable: F32. 49 frames: F32.
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 864, 480), 22_074 * Mb, block, 54));
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 864, 480), 22_516 * Mb, block, 54));
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(49, 864, 480), 22_516 * Mb, block, 54));
        // A busy card (the idle Swarm plus 1 GB more): the F32 headroom alone does not fit, so F16.
        Assert.Equal(DType.F16, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 864, 480), 21_000 * Mb, block, 54));
        // 17 and 33 frames at 480x272: under the flat margin, F32 on this card and on a 12 GB card with 9,000 MB free.
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(17, 480, 272), 22_081 * Mb, block, 54));
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(33, 480, 272), 9_000 * Mb, block, 54));
        // 81 frames at 480x272 on that 12 GB card: 1,577 MiB left beside the 7,423 MiB headroom: F32, every block streamed. At 864x480 the same card has no room for the headroom: F16.
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 480, 272), 9_000 * Mb, block, 54));
        Assert.Equal(DType.F16, MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 864, 480), 9_000 * Mb, block, 54));
        // The 24 GB plan of the default clip is unchanged: F16 headroom 14,806 MiB (14,718 before the widened-history term), 23 of 54 resident (asserted in TheDefaultClipsF16Cache... below).
        Assert.Equal(14_806, PlanFor(81, 864, 480, DType.F16).HeadroomBytes / Mb);
    }

    [Fact]
    public void TheLineIsWhereTheF32HeadroomAloneStopsFitting()
    {
        MovieRollMemoryPlan.Estimate f32 = PlanFor(81, 864, 480);
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, f32, f32.HeadroomBytes, BlockBytes, 54));
        Assert.Equal(DType.F16, MovieRollMemoryPlan.ChooseKvStorage(null, f32, f32.HeadroomBytes - 1, BlockBytes, 54));
        // Everything resident beside the headroom is F32 whatever the line.
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, f32, f32.HeadroomBytes + 54 * BlockBytes, BlockBytes, 54));
    }

    [Fact]
    public void TheAutoChoiceReadsFreeMemoryAsTheScopeDoesAndDoesNotDependOnWhatThePoolHolds()
    {
        // The 864x480 clip's F32 headroom is 21,350 MiB: it fits on a card with OtherBytes + SharedBytes + the headroom free, the line between F32 and F16.
        long f32Headroom = PlanFor(81, 864, 480).HeadroomBytes;
        long enough = OtherBytes + SharedBytes + f32Headroom;
        foreach (long pool in new[] { 0L, 2048 * Mb, 5120 * Mb })
        {
            // Exactly enough: F32 whatever earlier generations left in the allocator pool (an untrimmed read would see the pool as used and flip to F16).
            Assert.Equal(DType.F32, ChooseOnADevice(enough, pool));
            // One MiB short: F16, the same for every pool.
            Assert.Equal(DType.F16, ChooseOnADevice(enough - Mb, pool));
        }
        // The reading itself is the same: shared weights placed, pool trimmed.
        long reading = ReadFreeAfterShared(enough, pool: 0);
        Assert.Equal(reading, ReadFreeAfterShared(enough, pool: 3072 * Mb));
        Assert.Equal(enough - OtherBytes - SharedBytes, reading);
    }

    [Fact]
    public void ALoaderFedDitIsComparedOnTheBlockInFlightNotAlwaysNarrowed()
    {
        // With a loader the DiT keeps one block on the card: 48 GB free holds the F32 headroom beside it, so F32; a card without room narrows.
        MovieRollMemoryPlan.Estimate f32 = PlanFor(81, 864, 480);
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, f32, f32.HeadroomBytes + BlockBytes, BlockBytes, 0));
        Assert.Equal(DType.F16, MovieRollMemoryPlan.ChooseKvStorage(null, f32, f32.HeadroomBytes + BlockBytes - 1, BlockBytes, 0));
        Assert.Equal(DType.F32, MovieRollMemoryPlan.ChooseKvStorage(null, f32, 48_000 * Mb, BlockBytes, 0));
    }

    private static DType ChooseOnADevice(long capacityBytes, long poolBytes)
    {
        FakeDevice device = new(capacityBytes) { PoolBytes = poolBytes };
        device.Upload([device.Marker(OtherBytes)]);
        FakeDenoiser denoiser = new(device, Blocks, BlockBytes, SharedBytes);
        long free = MovieRollMemoryPlan.FreeAfterShared(device.Backend, denoiser.EnumerateSharedWeights());
        return MovieRollMemoryPlan.ChooseKvStorage(null, PlanFor(81, 864, 480), free, BlockBytes, Blocks);
    }

    private static long ReadFreeAfterShared(long capacityBytes, long pool)
    {
        FakeDevice device = new(capacityBytes) { PoolBytes = pool };
        device.Upload([device.Marker(OtherBytes)]);
        FakeDenoiser denoiser = new(device, Blocks, BlockBytes, SharedBytes);
        return MovieRollMemoryPlan.FreeAfterShared(device.Backend, denoiser.EnumerateSharedWeights());
    }

    [Fact]
    public void TheDefaultClipsF16CacheIsHalfTheF32OneAndLeavesMostOfTheDitResident()
    {
        MovieRollMemoryPlan.Estimate f32 = PlanFor(81, 864, 480);
        MovieRollMemoryPlan.Estimate f16 = PlanFor(81, 864, 480, DType.F16);

        // 534 frame-layers of 1,620 x 2,048 x 2 x 2 B: 13,271,040 B each, 7,087,... MB; exactly half of the F32 cache.
        Assert.Equal(534L * 13_271_040, f16.KvBytes);
        Assert.Equal(f32.KvBytes / 2, f16.KvBytes);
        Assert.InRange(f16.KvBytes / Mb, 6_750, 6_770);
        // The join stays F32; the F16 cache adds the widened history of one operand (K, then V): half a frame-layer per cached frame, 17 frames.
        Assert.Equal(f32.ConcatBytes + 17L * 1620 * 2048 * 2 * 4 / 2, f16.ConcatBytes);
        Assert.Equal(f32.ActivationBytes, f16.ActivationBytes);
        Assert.Equal(MovieRollMemoryPlan.SafetyBytes + f16.ActivationBytes + f16.KvBytes + f16.ConcatBytes, f16.HeadroomBytes);
        Assert.InRange(f16.HeadroomBytes / Mb, 14_800, 14_812);

        int prefix = PrefixFor(f16.HeadroomBytes);
        long free = CardBytes - OtherBytes - SharedBytes;
        // The F32 plan streams everything; the F16 plan keeps 23 of 54 blocks on the card, with the headroom and the streaming window beside them.
        Assert.Equal(0, PrefixFor(f32.HeadroomBytes));
        Assert.Equal(23, prefix);
        Assert.True(prefix * BlockBytes + f16.HeadroomBytes + StreamingWindowBytes() <= free);
        Assert.True((prefix + 1) * BlockBytes + f16.HeadroomBytes + StreamingWindowBytes() > free, "one more block would not fit");
    }

    [Fact]
    public void AMidSizedClipStaysFullyResidentOnceItsCacheIsF16()
    {
        // 480x272 at 81 frames: the F32 cache (4.5 GB) pushed the headroom over the flat margin and streamed blocks; F16 halves it, under the flat margin again.
        MovieRollMemoryPlan.Estimate f16 = PlanFor(81, 480, 272, DType.F16);

        Assert.Equal(6144 * Mb, f16.HeadroomBytes);
        Assert.Equal(Blocks, PrefixFor(f16.HeadroomBytes));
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

        /// <summary>Bytes the allocator pool retains from earlier work: counted as used by <see cref="FreeBytes"/> until the pool is trimmed.</summary>
        public long PoolBytes { get; set; }

        public long FreeBytes => _capacity - UsedBytes - PoolBytes;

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
                case "TrimMemoryPool":
                    device.PoolBytes = 0;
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
