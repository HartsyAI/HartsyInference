using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The chain DiT residency on the CPU, through the real <see cref="MiniMaxH3Pipeline"/> on tiny synthetic weights (the
/// two-block test DiT and the Duo fixture's tiny video VAE): today's lifecycle and the kept one give the same bytes in one test,
/// the counters say what was built, and a fault or a cancellation anywhere in a chain leaves nothing behind.</summary>
/// <remarks>Non-parallel: the fault sweep installs the process-wide tensor lifetime probe.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3ChainResidencyTests(ITestOutputHelper output)
{
    /// <summary>At most this many faulted chains, spread evenly over the events.</summary>
    private const int MaxFaultPoints = 300;

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void KeptReleasedAndTodaysLifecyclesGiveTheSameChain(int segments)
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);

        List<byte[]> today = tiny.Chain(segments, residency: null);

        using (MiniMaxH3ChainResidency kept = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue))
        {
            Assert.Equal(today, tiny.Chain(segments, kept));
            Assert.Equal(1, kept.TransformerUploads);
            Assert.Equal(segments - 1, kept.Keeps);
            Assert.False(kept.Kept);
        }

        // A device with almost nothing free: every boundary takes today's free, so every segment preloads again.
        using (MiniMaxH3ChainResidency tight = tiny.Pipeline.BeginChainResidency(_ => 1))
        {
            Assert.Equal(today, tiny.Chain(segments, tight));
            Assert.Equal(segments, tight.TransformerUploads);
            Assert.Equal(0, tight.Keeps);
        }
    }

    [Fact]
    public void ARequestStreamedOnAPreloadablePipelineUploadsNothingAndGivesTheSameFrames()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        List<byte[]> resident = tiny.Chain(2, residency: null);
        Assert.True(tiny.Pipeline.CanPreloadTransformer);
        Assert.Equal(tiny.Pipeline.TransformerWeightBytes, tiny.Pipeline.EstimateResidentWeightBytes());

        tiny.Pipeline.StreamTransformer = true;
        try
        {
            // Streamed, the pre-flight charges only the weight in flight: the largest upload plus its uncached cast.
            Assert.Equal(tiny.Pipeline.StreamedUploadBytes, tiny.Pipeline.EstimateResidentWeightBytes());
            Assert.InRange(tiny.Pipeline.StreamedUploadBytes, 1, tiny.Pipeline.TransformerWeightBytes * 5);
            using MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
            Assert.Equal(resident, tiny.Chain(2, residency));
            Assert.Equal(0, residency.TransformerUploads);
        }
        finally
        {
            tiny.Pipeline.StreamTransformer = false;
        }
    }

    [Fact]
    public void TheAlwaysStreamedBuildIsChargedNothingAsBefore()
    {
        // The bf16 build never preloads; its pre-flight charged no resident weight before per-request placement and still
        // charges none, so a request that passed then passes now, with or without the per-request flag.
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend, preloadTransformer: false);
        Assert.False(tiny.Pipeline.CanPreloadTransformer);
        Assert.Equal(0, tiny.Pipeline.EstimateResidentWeightBytes());
        tiny.Pipeline.StreamTransformer = true;
        try
        {
            Assert.Equal(0, tiny.Pipeline.EstimateResidentWeightBytes());
        }
        finally
        {
            tiny.Pipeline.StreamTransformer = false;
        }
    }

    [Fact]
    public void AStreamedDitsCachedCopiesAreReleasedWhenTheReserveDoesNotFitAndHeldWhenItDoes()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend, preloadTransformer: false);
        List<byte[]> today = tiny.Chain(3, residency: null);

        // Tight: today the cached copies would stay into the next segment uncounted; now every denoise releases them.
        MiniMaxH3ChainResidency tight = tiny.Pipeline.BeginChainResidency(_ => 1);
        using (tight)
        {
            Assert.Equal(today, tiny.Chain(3, tight));
            Assert.Equal(0, tight.TransformerUploads);
            Assert.Equal(0, tight.Keeps);
            Assert.Equal(3, tight.Releases);
            Assert.False(tight.Kept);
        }
        Assert.Equal(3, tight.Releases);

        // Roomy: held as today across each boundary, never counted as resident, and released when the chain ends.
        MiniMaxH3ChainResidency roomy = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        using (roomy)
        {
            Assert.Equal(today, tiny.Chain(3, roomy));
            Assert.Equal(3, roomy.Keeps);
            Assert.Equal(0, roomy.Releases);
            Assert.True(roomy.Kept);
            Assert.False(roomy.KeptResident);
        }
        Assert.False(roomy.Kept);
        Assert.Equal(1, roomy.Releases);
    }

    [Fact]
    public void AReserveAboveTheDenoiseFloorFreesTheDitAsToday()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        List<byte[]> today = tiny.Chain(3, residency: null);

        using MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        // The decode would need more beside the DiT than the denoise did: keeping it would raise the peak.
        Assert.Equal(today, tiny.Chain(3, residency, floor: MiniMaxH3TinyPipeline.Reserve - 1));
        Assert.Equal(3, residency.TransformerUploads);
        Assert.Equal(0, residency.Keeps);
    }

    [Fact]
    public void ATextEncodeOrATightBoundaryReleasesAKeptDit()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        long free = long.MaxValue;
        using MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => free);
        tiny.Segment(0, residency, keepAfter: true);
        Assert.True(residency.KeptResident);

        residency.EnsureRoom(1L << 20);
        Assert.True(residency.Kept);
        free = 1;
        residency.EnsureRoom(1L << 20);
        Assert.False(residency.Kept);
        int released = residency.Releases;

        free = long.MaxValue;
        tiny.Segment(1, residency, keepAfter: true);
        Assert.True(residency.Kept);
        residency.Release();
        Assert.False(residency.Kept);
        Assert.Equal(released + 1, residency.Releases);
        Assert.Equal(2, residency.TransformerUploads);
    }

    [Fact]
    public void ACancelledSegmentLeavesNothingKeptOrAlive()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        tiny.Chain(2, residency: null);

        using TensorFaultProbe probe = new();
        MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        try
        {
            tiny.Segment(0, residency, keepAfter: true);
            Assert.True(residency.Kept);
            Assert.Throws<OperationCanceledException>(() => tiny.Segment(1, residency, keepAfter: true,
                onProgress: _ => throw new OperationCanceledException()));
        }
        finally
        {
            residency.Dispose();
        }

        Assert.False(residency.Kept);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    /// <summary>The CPU-lane sweep: every third event of a masked two-segment kept chain (the full sweep is
    /// <see cref="EveryAllocationFaultInAChainReleasesEveryTensorFullSweep"/>, under <c>Category=Slow</c>).</summary>
    [Fact]
    public void EveryAllocationFaultInAChainReleasesEveryTensorAndTheResidency() => Sweep(MaxFaultPoints);

    [Fact]
    [Trait("Category", "Slow")]
    public void EveryAllocationFaultInAChainReleasesEveryTensorFullSweep() => Sweep(int.MaxValue);

    /// <summary>Faults the chain at up to <paramref name="faultPoints"/> allocation events, spread evenly. Every tensor the
    /// chain created must be released (no exclusions), and the residency must hold nothing once disposed.</summary>
    private void Sweep(int faultPoints)
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        // A first chain fills whatever the backend and the decoder cache, so every swept chain takes the same path.
        List<byte[]> warm = KeptChain(tiny);
        int events;
        using (TensorFaultProbe counter = new())
        {
            KeptChain(tiny);
            events = counter.Events;
        }

        List<string> failures = [];
        int stride = Math.Max(1, (int)Math.Min(int.MaxValue, ((long)events + faultPoints - 1) / faultPoints));
        int swept = 0;
        for (int n = 1; n <= events; n += stride)
        {
            swept++;
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
            Exception? error;
            try
            {
                error = Record.Exception(() => tiny.Chain(2, residency));
            }
            finally
            {
                residency.Dispose();
            }
            if (error is not InjectedTensorFault)
            {
                failures.Add($"event {n}: {(error is null ? "no fault raised" : error.GetType().Name + ": " + error.Message)}");
            }
            if (residency.Kept)
            {
                failures.Add($"event {n}: the residency still holds the DiT after the chain was disposed.");
            }
            failures.AddRange(probe.Leaks().Select(leak => $"event {n} ({probe.FaultSite}): {leak}"));
        }

        output.WriteLine($"{swept} faulted chains over {events} events (stride {stride}).");
        Assert.Equal(warm, KeptChain(tiny));
        Assert.True(events > 100, $"the sweep saw only {events} events.");
        Assert.True(failures.Count == 0, $"{failures.Count} problems over {events} events:{Environment.NewLine}"
            + string.Join(Environment.NewLine, failures.Take(40)));
    }

    [Fact]
    public void AnOutOfMemoryDecodeBesideAKeptDitReleasesItRetriesAndFinishesTheChain()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        List<byte[]> today = tiny.Chain(3, residency: null);
        TensorShape latent = tiny.DecoderLatentShape;

        // Armed once segment 0's last step has reported: the next tensor of the decoder's latent shape is the decode's own
        // input, and its allocation fails the way a device does.
        bool armed = false;
        bool fired = false;
        using TensorFaultProbe probe = new()
        {
            FailWhen = (creation, tensor) =>
            {
                if (!armed || fired || !creation || !tensor.Shape.Equals(latent))
                {
                    return false;
                }
                fired = true;
                return true;
            },
            MakeFault = message => new OutOfVramException(message),
        };
        List<byte[]> chain = [];
        MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        using (residency)
        {
            chain.Add(tiny.Segment(0, residency, keepAfter: true,
                onProgress: progress => armed |= progress.Step == progress.TotalSteps));
            chain.Add(tiny.Segment(1, residency, keepAfter: true));
            chain.Add(tiny.Segment(2, residency, keepAfter: false));
        }

        Assert.True(fired);
        Assert.True(residency.FellBack);
        Assert.Equal(today, chain);
        // Kept once, released by the fallback; the later segments preload again and free as a single generation does.
        Assert.Equal(1, residency.Keeps);
        Assert.Equal(3, residency.TransformerUploads);
        Assert.False(residency.Kept);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    [Fact]
    public void AnOutOfMemoryNextEncodeBesideAKeptDitReleasesItRetriesAndFinishesTheChain()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        List<byte[]> today = tiny.Chain(2, residency: null);

        List<byte[]> chain = [];
        MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        int resets = 0;
        using (residency)
        {
            chain.Add(tiny.Segment(0, residency, keepAfter: true));
            Assert.True(residency.KeptResident);

            // The next segment's conditioning, as the recipe runs it: two encodes into a list the reset clears, the second
            // of which runs out of memory beside the kept DiT on the first attempt.
            List<Tensor> encoded = [];
            using (TensorFaultProbe probe = new()
            {
                FailWhen = (creation, _) => creation && residency.Kept && encoded.Count == 1,
                MakeFault = message => new OutOfVramException(message),
            })
            {
                int count = MiniMaxH3RecipePipeline.ConditionBeside(residency, reserve: 1L << 20,
                    () =>
                    {
                        encoded.Add(tiny.EncodeLike(1));
                        encoded.Add(tiny.EncodeLike(2));
                        return encoded.Count;
                    },
                    () =>
                    {
                        resets++;
                        encoded.ForEach(static tensor => tensor.Dispose());
                        encoded.Clear();
                    });
                Assert.Equal(2, count);
                encoded.ForEach(static tensor => tensor.Dispose());
                List<string> leaks = probe.Leaks();
                Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            }
            Assert.Equal(1, resets);
            Assert.True(residency.FellBack);
            Assert.False(residency.Kept);

            chain.Add(tiny.Segment(1, residency, keepAfter: false));
        }

        Assert.Equal(today, chain);
        Assert.Equal(2, residency.TransformerUploads);
    }

    [Theory]
    [InlineData(107, false, false, new[] { true, false })]
    [InlineData(124, false, false, new[] { true, true, false })]
    [InlineData(124, true, false, new[] { false, false, false })]
    [InlineData(124, false, true, new[] { false, false, false })]
    public void TheRecipeKeepsTheDitOnlyBeforeALaterSegmentOfACarryOnlyChain(int total, bool referenced,
        bool phaseUnload, bool[] expectedKeepAfter)
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(total, 39, 73);
        Assert.Equal(expectedKeepAfter.Length, plan.Count);
        VideoRequest request = new()
        {
            Prompt = "x",
            ReferenceImages = referenced ? [new ImageData { Rgb = [1, 2, 3], Width = 1, Height = 1 }] : null,
        };
        MiniMaxH3ChainResidency? opened = null;
        List<bool> keepAfter = [];
        List<int> releasedBefore = [];
        MiniMaxH3RecipePipeline.RunChainWithResidency(request, plan, 5, 0,
            () => opened = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue), phaseUnload,
            (segmentRequest, segment, residency, keep) =>
            {
                Assert.Same(opened, residency);
                keepAfter.Add(keep);
                return FakeSegment(segment);
            },
            residency =>
            {
                Assert.Same(opened, residency);
                releasedBefore.Add(keepAfter.Count);
            },
            CancellationToken.None);

        Assert.Equal(expectedKeepAfter, keepAfter);
        Assert.Equal(phaseUnload ? Enumerable.Range(1, plan.Count - 1) : [], releasedBefore);
    }

    [Fact]
    public void AFaultInALaterSegmentDisposesTheRecipesResidency()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(124, 39, 73);
        MiniMaxH3ChainResidency? opened = null;
        Assert.Throws<InvalidOperationException>(() => MiniMaxH3RecipePipeline.RunChainWithResidency(
            new VideoRequest { Prompt = "x" }, plan, 5, 0,
            () => opened = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue), phaseUnload: false,
            (segmentRequest, segment, residency, keep) =>
            {
                if (segment.Index == 1)
                {
                    Assert.True(residency.Kept);
                    throw new InvalidOperationException("segment 1 failed");
                }
                residency.Needs = new MiniMaxH3SegmentNeeds(1, 1, long.MaxValue, keep);
                Assert.True(residency.DecideAfterDenoise(preloaded: true));
                return FakeSegment(segment);
            },
            _ => { },
            CancellationToken.None));

        Assert.NotNull(opened);
        Assert.False(opened!.Kept);
        Assert.Equal(1, opened.Releases);
    }

    private static VideoGenerationResult FakeSegment(MiniMaxH3ChainPlanner.Segment segment) => new()
    {
        Frames = [.. Enumerable.Range(0, segment.FrameCount)
            .Select(i => new VideoFrame { Rgb = [(byte)segment.Index, (byte)i, 0], Width = 1, Height = 1, Index = i })],
    };
    private static List<byte[]> KeptChain(MiniMaxH3TinyPipeline tiny)
    {
        using MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        return tiny.Chain(2, residency);
    }
}

/// <summary>The same chains on a CUDA device: the kept DiT is uploaded once and stays resident across the boundaries, the
/// output equals today's lifecycle, and once the chain is disposed the allocator is back where it was before the chain.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3ChainResidencyGpuTests
{
    /// <summary>How far free VRAM may fall between the pre-chain snapshot and the settled post-chain state.</summary>
    private const long FreeVramSlackBytes = 64L << 20;

    [CudaDeviceFact]
    public void TwoSegmentChainKeepsTheDitOnceAndReturnsTheAllocator() => RunOnCuda(2);

    [CudaDeviceFact]
    public void ThreeSegmentChainKeepsTheDitOnceAndReturnsTheAllocator() => RunOnCuda(3);

    private static void RunOnCuda(int segments)
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using MiniMaxH3TinyPipeline tiny = new(cuda);
        Tensor probeWeight = tiny.Transformer.EnumerateWeights().First();
        // Today's lifecycle first: it is the identity reference, and it leaves the cache in its settled single-run state.
        List<byte[]> today = tiny.Chain(segments, residency: null);
        DeviceMemoryUsage before = Settled(cuda);
        Assert.True(before.PoolUsedBytes >= 0 && before.ActivationBytes >= 0, $"the allocator figures are unavailable: {before.Describe()}");
        Assert.False(cuda.IsWeightResident(probeWeight));

        List<byte[]> kept = [];
        using (MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue))
        {
            for (int i = 0; i < segments; i++)
            {
                kept.Add(tiny.Segment(i, residency, keepAfter: i < segments - 1));
                Assert.Equal(i < segments - 1, cuda.IsWeightResident(probeWeight));
            }
            Assert.Equal(1, residency.TransformerUploads);
            Assert.Equal(segments - 1, residency.Keeps);
        }

        Assert.Equal(today, kept);
        Assert.False(cuda.IsWeightResident(probeWeight));
        DeviceMemoryUsage after = Settled(cuda);
        Assert.True(after.ActivationBytes == before.ActivationBytes && after.PoolUsedBytes == before.PoolUsedBytes
            && after.FreeBytes >= before.FreeBytes - FreeVramSlackBytes,
            $"before: {before.Describe()}; after: {after.Describe()}");
    }

    private static DeviceMemoryUsage Settled(IBackend cuda)
    {
        cuda.Sync();
        Tensor.DrainPendingFinalizerGpuCleanup();
        cuda.Sync();
        cuda.TrimMemoryPool();
        return cuda.GetDeviceMemoryUsage();
    }
}

/// <summary>A real <see cref="MiniMaxH3Pipeline"/> on tiny synthetic weights: the two-block test DiT and the Duo fixture's tiny
/// video VAE decoder, no audio decoder, a 64x64 five-frame clip and two steps. Every segment after the first carries what a chain
/// segment carries: video and audio denoise masks that preserve a head, with source rows (the carried tail's encode).</summary>
internal sealed class MiniMaxH3TinyPipeline : IDisposable
{
    private const int Size = 64, Frames = 5, Steps = 2, BaseSeed = 17;

    /// <summary>The needs a test sets beside the DiT unless it passes its own: above the tight tests' one free byte.</summary>
    public const long Reserve = 1L << 20;
    private readonly SafeTensorsLoader _vaeWeights = new();
    private const int MaxSegments = 3;
    private readonly Tensor _text;
    private readonly List<Tensor> _widened = [];

    /// <summary>Each later segment's carried-tail source rows, made before any test probe so a fault sweep sees only the pipeline's tensors.</summary>
    private readonly List<(Tensor Video, Tensor Audio)> _sources = [];

    /// <param name="preloadTransformer">False builds the streamed-DiT pipeline, whose denoise leaves whatever the backend cached.</param>
    /// <param name="withAudio">Also decode the soundtrack, with the Duo fixture's tiny audio VAE decoder.</param>
    public MiniMaxH3TinyPipeline(IBackend backend, bool preloadTransformer = true, bool withAudio = false)
    {
        Transformer = BuildTransformer();
        _vaeWeights.Load(Path.Combine("Fixtures/Duo", "duo_l3b_codec_stream.safetensors"));
        MiniMaxH3VideoVaeDecoder decoder = BuildDecoder(_vaeWeights, tileSize: 64);
        Pipeline = new MiniMaxH3Pipeline(backend, Transformer, decoder, withAudio ? BuildAudioDecoder() : null, preloadTransformer);
        _text = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(5, MiniMaxH3DuoForwardTests.TextDim),
            MiniMaxH3DuoForwardTests.Values(2, 5 * MiniMaxH3DuoForwardTests.TextDim));
        MiniMaxH3Config config = Transformer.Config;
        for (int index = 1; index < MaxSegments; index++)
        {
            _sources.Add((
                MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(VideoRows, config.VideoPatchDim),
                    MiniMaxH3DuoForwardTests.Values(40 + index, VideoRows * config.VideoPatchDim)),
                MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(AudioRows, config.AudioChannels),
                    MiniMaxH3DuoForwardTests.Values(50 + index, AudioRows * config.AudioChannels))));
        }
    }

    /// <summary>The two-block test DiT with the checkpoint's RoPE inverse frequencies, which the pipeline builds its tables from.</summary>
    public static MiniMaxH3Transformer BuildTransformer()
    {
        float[] invFreq = MiniMaxH3Rope.DefaultInvFreq(16);
        return MiniMaxH3DuoForwardTests.Transformer(2,
            edit: weights => weights["rope.inv_freq"] = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(invFreq.Length), invFreq));
    }

    /// <summary>The Duo fixture's tiny video VAE decoder from <paramref name="weights"/> (the fixture, loaded), cutting
    /// <paramref name="tileSize"/>-pixel tiles.</summary>
    public static MiniMaxH3VideoVaeDecoder BuildDecoder(SafeTensorsLoader weights, int tileSize)
    {
        MiniMaxH3VideoVaeDecoder decoder = new(new MiniMaxH3VideoVaeConfig
        {
            Heads = 2, DimHead = 8, NumLayers = 1, TileSize = tileSize, TileOverlapMin = 16,
        });
        decoder.LoadWeights(weights.GetAllTensors()
            .Where(kv => kv.Key.StartsWith("video.w.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["video.w.".Length..], kv => kv.Value));
        return decoder;
    }

    /// <summary>The fixture's audio decoder. Its parameters are stored as BF16 and read widened, as the parity test reads them;
    /// the decoder borrows the widened copies, so they live as long as this pipeline.</summary>
    private MiniMaxH3AudioVaeDecoder BuildAudioDecoder()
    {
        Dictionary<string, Tensor> weights = _vaeWeights.GetAllTensors()
            .Where(kv => kv.Key.StartsWith("audio.w.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["audio.w.".Length..], kv => kv.Value);
        foreach (string key in weights.Keys.ToList())
        {
            if (weights[key].DType != DType.F32)
            {
                Tensor wide = weights[key].CastTo(DType.F32);
                _widened.Add(wide);
                weights[key] = wide;
            }
        }
        MiniMaxH3AudioVaeDecoder audio = new(new MiniMaxH3AudioVaeConfig { DecoderInputChannels = 16, DecoderDim = 128 });
        audio.LoadWeights(weights);
        return audio;
    }

    private static int VideoRows => MiniMaxH3Geometry.VideoLatentFrames(Frames) * (Size / 32) * (Size / 32);

    private static int AudioRows => MiniMaxH3Geometry.AudioLatentFrames(Frames) * 2;

    public MiniMaxH3Transformer Transformer { get; }

    /// <summary>The <c>[1, 24, T, H/16, W/16]</c> latent the video decode unpacks as its first tensor.</summary>
    public TensorShape DecoderLatentShape =>
        new([1L, Transformer.Config.LatentsDim, MiniMaxH3Geometry.VideoLatentFrames(Frames) * Transformer.Config.PatchT,
            Size / 16, Size / 16]);

    /// <summary>A stand-in for one conditioning encode's output: a new host tensor the caller owns.</summary>
    public Tensor EncodeLike(int seed) =>
        HartsyInference.Diffusion.Utilities.SeedGenerator.CreateNoise(new TensorShape(VideoRows, Transformer.Config.VideoPatchDim), seed);

    public MiniMaxH3Pipeline Pipeline { get; }

    /// <summary>Runs <paramref name="segments"/> segments with distinct seeds, as a chain does, and returns each one's frames.
    /// <paramref name="decodeReserve"/> and <paramref name="floor"/> set the needs a kept DiT is counted against.</summary>
    public List<byte[]> Chain(int segments, MiniMaxH3ChainResidency? residency, long decodeReserve = Reserve, long floor = long.MaxValue)
    {
        List<byte[]> frames = [];
        for (int i = 0; i < segments; i++)
        {
            frames.Add(Segment(i, residency, keepAfter: i < segments - 1, decodeReserve, floor));
        }
        return frames;
    }

    /// <summary>One segment's frames, concatenated.</summary>
    public byte[] Segment(int index, MiniMaxH3ChainResidency? residency, bool keepAfter, long decodeReserve = Reserve,
        long floor = long.MaxValue, Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        if (residency is not null)
        {
            residency.Needs = new MiniMaxH3SegmentNeeds(decodeReserve, keepAfter ? decodeReserve : 0, floor, keepAfter);
        }
        int videoRows = VideoRows, audioRows = AudioRows;
        MiniMaxH3Config config = Transformer.Config;
        int patchArea = config.PatchT * config.PatchH * config.PatchW;
        // A carried head: the first half of each stream's rows is preserved, the rest denoised.
        float[] videoFeatures = Head(videoRows * patchArea, videoRows / 2 * patchArea);
        float[] audioFeatures = Head(audioRows, audioRows / 2);
        Tensor? videoSource = index == 0 ? null : _sources[index - 1].Video;
        Tensor? audioSource = index == 0 ? null : _sources[index - 1].Audio;
        MiniMaxH3GenerationRequest request = new()
        {
            Width = Size,
            Height = Size,
            LatentFrames = MiniMaxH3Geometry.VideoLatentFrames(Frames),
            AudioLatentFrames = MiniMaxH3Geometry.AudioLatentFrames(Frames),
            FrameCount = Frames,
            Steps = Steps,
            Seed = BaseSeed + index,
            VideoDenoiseMaskRows = index == 0 ? null : Pool(videoFeatures, patchArea),
            VideoDenoiseFeatureMaskValues = index == 0 ? null : videoFeatures,
            VideoDenoiseSourceRows = videoSource,
            AudioDenoiseMaskRows = index == 0 ? null : Pool(audioFeatures, 1),
            AudioDenoiseFeatureMaskRows = index == 0 ? null : audioFeatures,
            AudioDenoiseSourceRows = audioSource,
        };
        MiniMaxH3Pipeline.Result result = Pipeline.Generate(_text, request, onProgress: onProgress, chainResidency: residency,
            cancel: cancel);
        Assert.True(result.Frames.Length > 0);
        return [.. result.Frames.SelectMany(static frame => frame)];
    }

    /// <summary>Zero (preserved) for the first <paramref name="preserved"/> values, one (denoised) after.</summary>
    private static float[] Head(int count, int preserved) =>
        [.. Enumerable.Range(0, count).Select(i => i < preserved ? 0f : 1f)];

    /// <summary>The pooled token row of each patch, as the recipe's mask preparation derives it.</summary>
    private static float[] Pool(float[] features, int patchArea) =>
        [.. Enumerable.Range(0, features.Length / patchArea)
            .Select(row => MiniMaxH3Masking.QuantizeTokenMask(features.AsSpan(row * patchArea, patchArea).ToArray().Max()))];

    public void Dispose()
    {
        Pipeline.Dispose();
        _text.Dispose();
        foreach ((Tensor video, Tensor audio) in _sources)
        {
            video.Dispose();
            audio.Dispose();
        }
        _widened.ForEach(static tensor => tensor.Dispose());
        _vaeWeights.Dispose();
    }
}
