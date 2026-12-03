using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>FastFrames-L's block placement on a 24 GB RTX 4090, replayed with a fake device whose free memory falls as weights are preloaded and
/// uploaded. The numbers are the measured run's: 22,645 MB free with a live SwarmUI and ComfyUI on the card, 4,596 MB taken by the shared weights,
/// the refiner and the decoder before the placement (free after shared 18,049 MB), and 40 BF16 blocks of about 670 MB. A 9-frame clip keeps a
/// 3-latent-frame cache resident; an 81-frame clip offloads its 21-frame cache and keeps one block's join on the device.</summary>
public sealed class FastFramesPlacement24GbTests
{
    private const long Mb = 1L << 20;
    private const int Blocks = 40;
    private const int TokensPerFrame = 30 * 52;
    private const int Hidden = 5120;
    /// <summary>A Wan2.1-14B block in BF16: about 351.4 M parameters.</summary>
    private const long BlockBytes = 702_800_000;
    /// <summary>The shared weights, the refiner and the decoder, uploaded before the placement measures free memory.</summary>
    private const long PreloadedBeforePlacement = 4596 * Mb;

    [Theory]
    [InlineData(3, false, 22645, 14)]
    [InlineData(21, true, 22649, 18)]
    public void ResidentWindowHeadroomAndMarginNeverExceedTheFreeMemoryOverAClip(int latentFrames, bool offload, long freeMb, int expectedPrefix)
    {
        FakeDevice device = new(freeMb * Mb);
        FakeDenoiser denoiser = new(device, Blocks, BlockBytes, PreloadedBeforePlacement);
        long kvNeed = KvNeed(latentFrames, offload);
        long window = StreamingWindow.Bytes(denoiser, BlockStreamingOptions.DefaultPrefetchAhead);
        long margin = FastFramesPipeline.PlacementMarginBytes(StreamingWindow.WidestBlockBytes(denoiser));
        long headroom = FastFramesPipeline.PlacementHeadroomBytes(kvNeed, window, margin, overrideBytes: null);

        using BlockStreamingScope scope = BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = device.Backend,
            Denoiser = denoiser,
            ModelName = "FF-L",
            HeadroomBytes = headroom,
            Mode = LowVramMode.Auto,
        });

        Assert.Equal(expectedPrefix, scope.ResidentPrefixBlocks);
        long freeAfterShared = freeMb * Mb - PreloadedBeforePlacement;
        // Two denoising steps and the cache pass of each frame: every block's hook, pass after pass, as ForwardFrame calls it.
        for (int pass = 0; pass < 3 * latentFrames; pass++)
        {
            for (int b = 0; b < Blocks; b++) denoiser.BeforeBlockForward?.Invoke(b);
            scope.EndStep();
        }

        // The peak is read at each upload, inside the hook, where the window is widest (the upload of k + prefetchAhead before k - 1 is evicted).
        long peakGenerator = device.PeakUsedBytes - PreloadedBeforePlacement;
        Assert.True(peakGenerator + kvNeed + FastFramesPipeline.DefaultStreamingHeadroomBytes + margin <= freeAfterShared,
            $"{peakGenerator >> 20} MiB of generator weights on the device at the peak leave less than the cache ({kvNeed >> 20} MiB), the activations "
            + $"and the margin ({margin >> 20} MiB) of the {freeAfterShared >> 20} MiB the placement measured");
        Assert.Equal((long)(expectedPrefix + BlockStreamingOptions.DefaultPrefetchAhead + 2) * BlockBytes, peakGenerator);
    }

    [Fact]
    public void TheHeadroomTermsMatchTheMeasuredPlanLines()
    {
        FakeDevice device = new(22645 * Mb);
        FakeDenoiser denoiser = new(device, Blocks, BlockBytes, PreloadedBeforePlacement);
        long window = StreamingWindow.Bytes(denoiser, BlockStreamingOptions.DefaultPrefetchAhead);

        // The measured plan lines printed headroom 7453 MB (9 frames, resident cache) and 4985 MB (81 frames, offloaded) before the margin.
        Assert.InRange((KvNeed(3, offload: false) + FastFramesPipeline.DefaultStreamingHeadroomBytes + window) / Mb, 7450, 7455);
        Assert.InRange((KvNeed(21, offload: true) + FastFramesPipeline.DefaultStreamingHeadroomBytes + window) / Mb, 4982, 4987);
    }

    [Fact]
    public void TheUnprimedWindowIsOneBlockOnceTheWindowIsFullAndNothingWhenResident()
    {
        Assert.Equal(670 * Mb, FastFramesPipeline.UnprimedWindowBytes(streamedBlocks: 22, prefetchAhead: 2, widestBlockBytes: 670 * Mb));
        Assert.Equal(670 * Mb, FastFramesPipeline.UnprimedWindowBytes(streamedBlocks: 4, prefetchAhead: 2, widestBlockBytes: 670 * Mb));
        Assert.Equal(0, FastFramesPipeline.UnprimedWindowBytes(streamedBlocks: 3, prefetchAhead: 2, widestBlockBytes: 670 * Mb));
        Assert.Equal(0, FastFramesPipeline.UnprimedWindowBytes(streamedBlocks: 0, prefetchAhead: 2, widestBlockBytes: 670 * Mb));
    }

    [Fact]
    public void AClipThePlacementCannotMakeRoomForIsRefusedBeforeAFrameRuns()
    {
        long kv = 3748 * Mb, unprimed = 670 * Mb;
        long allowance = FastFramesPipeline.DefaultStreamingHeadroomBytes;
        long need = kv + allowance + unprimed;
        FastFramesPipeline.CheckPlacedFits("FF-L", kv, allowance, unprimed, 3, cacheForcedResident: false, freeBytes: need, totalBytes: 24082 * Mb);

        InvalidOperationException refused = Assert.Throws<InvalidOperationException>(() => FastFramesPipeline.CheckPlacedFits(
            "FF-L", kv, allowance, unprimed, 3, cacheForcedResident: false, freeBytes: need - 1, totalBytes: 24082 * Mb));
        Assert.Contains("frame cache 3748 MB", refused.Message);
        Assert.Contains("streaming window 670 MB", refused.Message);
        Assert.Contains("a retry places the generator again", refused.Message);
        Assert.DoesNotContain("offload", refused.Message);

        // A backend that reports no VRAM is not checked.
        FastFramesPipeline.CheckPlacedFits("FF-L", kv, allowance, unprimed, 3, cacheForcedResident: false, freeBytes: 0, totalBytes: 0);
    }

    [Fact]
    public void ACacheForcedResidentIsCheckedAloneAndItsRefusalNamesOffloading()
    {
        long kv = 3748 * Mb;
        FastFramesPipeline.CheckPlacedFits("FF-L", kv, 0, 0, 3, cacheForcedResident: true, freeBytes: kv, totalBytes: 24082 * Mb);

        InvalidOperationException refused = Assert.Throws<InvalidOperationException>(() => FastFramesPipeline.CheckPlacedFits(
            "FF-L", kv, 0, 0, 3, cacheForcedResident: true, freeBytes: kv - 1, totalBytes: 24082 * Mb));
        Assert.Contains("needs 3748 MB free after placing the generator", refused.Message);
        Assert.Contains("offload to host memory", refused.Message);
        Assert.Contains("a retry places the generator again", refused.Message);
    }

    private static long KvNeed(int latentFrames, bool offload) =>
        FastFramesPipeline.KvNeedBytes(offload ? 1 : Blocks, latentFrames, TokensPerFrame, Hidden, DType.F16);

    /// <summary>A device of fixed capacity. Each weight is one marker tensor with a byte size; preloads and streamed uploads take it from the free
    /// memory, frees and evictions give it back.</summary>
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
            PeakUsedBytes = Math.Max(PeakUsedBytes, UsedBytes);
        }

        public long PeakUsedBytes { get; private set; }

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
                    return (device.FreeBytes, 24082 * Mb);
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
