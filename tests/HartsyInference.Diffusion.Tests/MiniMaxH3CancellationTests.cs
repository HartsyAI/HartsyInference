using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Cancellation of the MiniMax-H3 video path on the CPU. A cancel is injected at a tensor event (the lifetime probe
/// cancels the token instead of failing the allocation), and the test counts the events that still run before the
/// <see cref="OperationCanceledException"/>: that count is the stop bound. Every tensor created before the throw must be
/// released, a kept DiT must be released, and a token that is never cancelled must change neither the output bits nor the
/// number of tensors made.</summary>
/// <remarks>Non-parallel: the probe is a process-wide seam and the chunked route sets a global knob.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3CancellationTests(ITestOutputHelper output)
{
    /// <summary>At most this many cancel points per sweep, spread evenly over the events.</summary>
    private const int MaxCancelPoints = 300;

    public static TheoryData<MiniMaxH3TinyRoute> Routes =>
    [
        MiniMaxH3TinyRoute.Dense,
        MiniMaxH3TinyRoute.DenseTimestepRows,
        MiniMaxH3TinyRoute.Chunked,
        MiniMaxH3TinyRoute.Sharded,
        MiniMaxH3TinyRoute.CurveTable,
        MiniMaxH3TinyRoute.TextAtHidden,
    ];

    public static TheoryData<MiniMaxH3TinyRoute> SweptRoutes =>
    [
        MiniMaxH3TinyRoute.Dense,
        MiniMaxH3TinyRoute.Chunked,
        MiniMaxH3TinyRoute.Sharded,
    ];

    [Theory]
    [MemberData(nameof(Routes))]
    public void ALiveTokenLeavesEveryForwardBitIdenticalAndMakesNoExtraTensor(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        (byte[] plain, int plainEvents) = CountedForward(forward, CancellationToken.None);
        using CancellationTokenSource live = new();
        (byte[] watched, int watchedEvents) = CountedForward(forward, live.Token);

        Assert.Equal(plain, watched);
        Assert.Equal(plainEvents, watchedEvents);
    }

    [Fact]
    public void ALiveTokenLeavesEverySegmentBitIdenticalAndMakesNoExtraTensor()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        tiny.Segment(0, residency: null, keepAfter: false);
        using CancellationTokenSource live = new();
        for (int index = 0; index < 2; index++)
        {
            (byte[] plain, int plainEvents) = CountedSegment(tiny, index, CancellationToken.None);
            (byte[] watched, int watchedEvents) = CountedSegment(tiny, index, live.Token);
            Assert.Equal(plain, watched);
            Assert.Equal(plainEvents, watchedEvents);
        }
    }

    [Theory]
    [MemberData(nameof(SweptRoutes))]
    public void ACancelledForwardStopsWithinOneBlockAndReleasesEveryTensor(MiniMaxH3TinyRoute route)
    {
        // A block's events are the difference one more block makes; everything else (embeds, refiner, final layer) is fixed.
        int two = ForwardEvents(route, 2), three = ForwardEvents(route, 3);
        int block = three - two, fixedWork = two - 2 * block;
        using MiniMaxH3TinyForward forward = new(route, layers: 3);
        CountedForward(forward, CancellationToken.None);

        Sweep sweep = SweepCancels(three, token =>
        {
            (Tensor video, Tensor audio) = forward.Run(forward.Primary,
                route == MiniMaxH3TinyRoute.Sharded ? forward.Shard : null, cancel: token);
            video.Dispose();
            audio.Dispose();
        });

        output.WriteLine($"{route}: {three} events, block {block}, fixed {fixedWork}; {sweep.Describe()}");
        sweep.AssertClean();
        Assert.True(sweep.Cancelled > 0, "no cancel point stopped the forward.");
        // Pre-change, a forward never observed the token and ran all of its events after a cancel.
        Assert.True(sweep.MaxAfter <= block + fixedWork, $"a cancel ran {sweep.MaxAfter} more events, over one block ({block}) plus the fixed work ({fixedWork}).");
    }

    [Fact]
    public void ACancelAnywhereInAKeptSegmentSurfacesAsCancellationAndReleasesEverything()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        List<byte[]> warm = KeptChain(tiny);

        // Where each step ends, from an uncancelled run of the segment that is swept below.
        List<int> stepEnds = [];
        int events;
        using (MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue))
        {
            tiny.Segment(0, residency, keepAfter: true);
            using TensorFaultProbe counter = new();
            tiny.Segment(1, residency, keepAfter: false, onProgress: _ => stepEnds.Add(counter.Events));
            events = counter.Events;
        }
        int stepEvents = stepEnds[1] - stepEnds[0];

        List<string> failures = [];
        int maxDenoiseAfter = 0, decodeCancels = 0;
        int stride = Math.Max(1, events / MaxCancelPoints);
        for (int n = 1; n <= events; n += stride)
        {
            using CancellationTokenSource source = new();
            MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
            Exception? error;
            int after;
            List<string> leaks;
            try
            {
                tiny.Segment(0, residency, keepAfter: true);
                Assert.True(residency.KeptResident);
                using TensorFaultProbe probe = CancelAt(n, source);
                error = Record.Exception(() => tiny.Segment(1, residency, keepAfter: false, cancel: source.Token));
                after = probe.Events - n;
                leaks = probe.Leaks();
            }
            finally
            {
                residency.Dispose();
            }
            if (!source.IsCancellationRequested)
            {
                // Past this run's last event: the counted run also filled a cache the later runs reuse.
                continue;
            }
            if (error is not OperationCanceledException)
            {
                failures.Add($"event {n}: {(error is null ? "the segment returned a result" : error.GetType().Name + ": " + error.Message)}");
            }
            if (residency.Kept)
            {
                failures.Add($"event {n}: the residency still holds the DiT.");
            }
            failures.AddRange(leaks.Select(leak => $"event {n}: {leak}"));
            if (n <= stepEnds[^1])
            {
                maxDenoiseAfter = Math.Max(maxDenoiseAfter, after);
            }
            else
            {
                decodeCancels++;
            }
        }

        output.WriteLine($"{events} events, {stepEvents} a step; the longest denoise stop ran {maxDenoiseAfter}; {decodeCancels} decode cancels.");
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures.Take(40)));
        Assert.True(decodeCancels > 0, "no cancel point landed in the decode.");
        // Pre-change a cancel mid-step ran the rest of the step; now it stops at the next block or step.
        Assert.True(maxDenoiseAfter < stepEvents, $"a denoise cancel ran {maxDenoiseAfter} more events; a step is {stepEvents}.");
        // Nothing a cancelled segment left behind changes the next chain.
        Assert.Equal(warm, KeptChain(tiny));
    }

    [Fact]
    public void AnAlreadyCancelledTokenStopsBeforeTheFirstTensor()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        using CancellationTokenSource source = new();
        source.Cancel();
        using TensorFaultProbe probe = new();

        Assert.Throws<OperationCanceledException>(() => tiny.Segment(0, residency: null, keepAfter: false, cancel: source.Token));
        Assert.Equal(0, probe.Events);
    }

    [Fact]
    public void ACancelBetweenSegmentsStopsTheChainAndReleasesTheKeptDit()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyPipeline tiny = new(backend);
        tiny.Chain(2, residency: null);
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(124, 39, 73);
        using CancellationTokenSource source = new();
        MiniMaxH3ChainResidency? opened = null;
        List<int> ran = [];

        using TensorFaultProbe probe = new();
        Assert.Throws<OperationCanceledException>(() => MiniMaxH3RecipePipeline.RunChainWithResidency(
            new VideoRequest { Prompt = "x" }, plan, 5, 0,
            () => opened = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue), phaseUnload: false,
            (segmentRequest, segment, residency, keep) =>
            {
                ran.Add(segment.Index);
                byte[] frames = tiny.Segment(segment.Index, residency, keep, cancel: source.Token);
                // The user cancels while segment 0 is being assembled into the chain.
                source.Cancel();
                return new VideoGenerationResult
                {
                    Frames = [new VideoFrame { Rgb = frames, Width = 1, Height = frames.Length / 3, Index = 0 }],
                };
            },
            _ => { },
            source.Token));

        Assert.Equal([0], ran);
        Assert.NotNull(opened);
        Assert.Equal(1, opened!.Keeps);
        Assert.False(opened.Kept);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    [Fact]
    public void ACancelledDecodeStopsAtTheNextTileRowOrChunkAndReleasesEveryTensor()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine("Fixtures/Duo", "duo_l3b_codec_stream.safetensors"));
        using MiniMaxH3VideoVaeDecoder decoder = MiniMaxH3TinyPipeline.BuildDecoder(weights, tileSize: 32);
        using CpuBackend backend = new();
        // Eight latent frames decode as two temporal chunks; 64 pixels at 32-pixel tiles cut at least two rows of tiles.
        using Tensor latent = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape([1L, 24, 8, 4, 4]),
            MiniMaxH3DuoForwardTests.Values(9, 24 * 8 * 4 * 4));
        Assert.True(decoder.Config.SplitTiles(64).Start.Length >= 2);
        byte[] plain = DecodeBytes(decoder, backend, latent, CancellationToken.None);
        int events;
        using (TensorFaultProbe counter = new())
        {
            using CancellationTokenSource live = new();
            Assert.Equal(plain, DecodeBytes(decoder, backend, latent, live.Token));
            events = counter.Events;
        }

        Sweep sweep = SweepCancels(events, token => DecodeBytes(decoder, backend, latent, token));

        output.WriteLine($"decode: {events} events; {sweep.Describe()}");
        sweep.AssertClean();
        Assert.True(sweep.Cancelled > 0, "no cancel point stopped the decode.");
        // Two chunks of at least two tile rows: one row of one chunk is at most half of the decode. Pre-change it ran all of it.
        Assert.True(sweep.MaxAfter * 2 < events, $"a cancel ran {sweep.MaxAfter} of the decode's {events} events.");
    }

    [Fact]
    public void ACancelledTextEncodeStopsAtTheNextLayerAndReleasesEveryTensor()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder();
        using MiniMaxH3TextEncoder encoder = tower.Encoder;
        using Qwen2Tokenizer tokenizer = new();
        using CpuBackend backend = new();
        MiniMaxH3TextEncoding.Encoded presentation = MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, "a red fox", null);
        byte[] plain = EncodeBytes(encoder, backend, presentation, CancellationToken.None);
        int events;
        using (TensorFaultProbe counter = new())
        {
            using CancellationTokenSource live = new();
            Assert.Equal(plain, EncodeBytes(encoder, backend, presentation, live.Token));
            events = counter.Events;
        }

        Sweep sweep = SweepCancels(events, token => EncodeBytes(encoder, backend, presentation, token));

        output.WriteLine($"text encode: {events} events over {MiniMaxH3TinyRecipe.TextLayers} layers; {sweep.Describe()}");
        sweep.AssertClean();
        Assert.True(sweep.Cancelled > 0, "no cancel point stopped the encode.");
        Assert.True(sweep.MaxAfter * MiniMaxH3TinyRecipe.TextLayers <= events,
            $"a cancel ran {sweep.MaxAfter} of the encode's {events} events; one of {MiniMaxH3TinyRecipe.TextLayers} layers is the bound.");
    }

    [Fact]
    public void ACancelledEncodeStoresNothingInThePromptCache()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder();
        using MiniMaxH3TextEncoder encoder = tower.Encoder;
        using Qwen2Tokenizer tokenizer = new();
        using CpuBackend backend = new();
        PromptEncodingCache cache = new(PromptEncodingCache.DefaultMaxEntries, PromptEncodingCache.DefaultMaxBytes);
        (MiniMaxH3PromptEncodes.Presented positive, MiniMaxH3PromptEncodes.Presented? negative) =
            MiniMaxH3PromptEncodes.Present(tokenizer.EncodeRawByteLevel, "a red fox", [], [], "blurry", null, 0);
        using CancellationTokenSource source = new();
        int releases = 0;

        using TensorFaultProbe probe = new();
        Assert.Throws<OperationCanceledException>(() => MiniMaxH3PromptEncodes.Resolve(cache,
            new MiniMaxH3PromptEncodes.Encode(positive.Key, () =>
            {
                MiniMaxH3TextEncoder.Result result = encoder.Encode(backend, positive.Presentation, null, source.Token);
                // The positive finished; the user cancels during the negative.
                source.Cancel();
                return result;
            }),
            new MiniMaxH3PromptEncodes.Encode(negative!.Key,
                () => encoder.Encode(backend, negative.Presentation, null, source.Token)),
            preload: () => { }, sync: () => { }, release: () => releases++));

        Assert.Equal(0, cache.Count);
        Assert.Equal(0L, cache.Bytes);
        Assert.Equal(1, releases);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    public static TheoryData<string> EngineStages => ["before", "text", "block", "decode"];

    /// <summary>Through the engine's video service, as the CLI and the server call it: a cancel at each stage throws
    /// <see cref="OperationCanceledException"/> (never a result or another failure), releases every tensor the request made
    /// on the worker thread, and the next request on the same cached pipeline matches the one before the cancel.</summary>
    [Theory]
    [MemberData(nameof(EngineStages))]
    public async Task ACancelThroughTheEngineSurfacesAsCancellationAndLeavesThePipelineAsItWas(string stage)
    {
        string family = "minimax-h3-cancel-" + stage;
        VideoRecipeRegistry.Register(new MiniMaxH3TinyRecipe(family));
        string checkpoint = Path.Combine(Path.GetTempPath(), family + "-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(checkpoint);
        try
        {
            using InferenceEngine engine = new("cpu");
            ModelSpec spec = new() { Requested = family, Modality = Modality.Video, LocalPath = checkpoint };
            VideoRequest request = new()
            {
                Prompt = "a lighthouse at dusk", Width = 64, Height = 64, Frames = 5, Steps = 2, CfgScale = 1f, Seed = 3,
            };
            byte[] before = Frames(await engine.Video.GenerateAsync(spec, request));
            // A prompt the cache has not seen, so a text-stage cancel lands in the encoder rather than on a hit.
            VideoRequest cancelled = request with { Prompt = "a lighthouse at dawn" };

            using CancellationTokenSource source = new();
            string marker = stage switch
            {
                "text" => "MiniMaxH3TextEncoder",
                "block" => "MiniMaxH3Transformer.ForwardNamedBlock",
                "decode" => "MiniMaxH3VideoVaeDecoder",
                _ => "",
            };
            if (stage == "before")
            {
                source.Cancel();
            }
            int hits = 0;
            using (TensorFaultProbe probe = new(followAsyncFlow: true)
            {
                FailWhen = (creation, _) =>
                {
                    if (creation && marker.Length > 0 && !source.IsCancellationRequested
                        && new StackTrace(false).ToString().Contains(marker, StringComparison.Ordinal) && ++hits == 2)
                    {
                        source.Cancel();
                    }
                    return false;
                },
            })
            {
                await Assert.ThrowsAnyAsync<OperationCanceledException>(
                    () => engine.Video.GenerateAsync(spec, cancelled, cancel: source.Token));
                List<string> leaks = probe.Leaks();
                Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
                Assert.True(stage == "before" || hits >= 2, $"the {stage} stage was never reached.");
                Assert.True(stage is "before" or "text" || probe.Created.Count > 10, $"the probe saw only {probe.Created.Count} tensors.");
                output.WriteLine($"{stage}: cancelled after {probe.Created.Count} tensors.");
            }

            Assert.Equal(before, Frames(await engine.Video.GenerateAsync(spec, request)));
        }
        finally
        {
            Directory.Delete(checkpoint, recursive: true);
        }
    }

    private static byte[] Frames(VideoGenerationResult result) => [.. result.Frames.SelectMany(static frame => frame.Rgb)];

    private static (byte[] Bytes, int Events) CountedForward(MiniMaxH3TinyForward forward, CancellationToken cancel)
    {
        using TensorFaultProbe counter = new();
        (Tensor video, Tensor audio) = forward.Run(forward.Primary,
            forward.Route == MiniMaxH3TinyRoute.Sharded ? forward.Shard : null, cancel: cancel);
        using (video)
        using (audio)
        {
            return (MiniMaxH3TinyForward.Bytes(video, audio), counter.Events);
        }
    }

    private static int ForwardEvents(MiniMaxH3TinyRoute route, int layers)
    {
        using MiniMaxH3TinyForward forward = new(route, layers);
        CountedForward(forward, CancellationToken.None);
        return CountedForward(forward, CancellationToken.None).Events;
    }

    private static (byte[] Bytes, int Events) CountedSegment(MiniMaxH3TinyPipeline tiny, int index, CancellationToken cancel)
    {
        using TensorFaultProbe counter = new();
        byte[] bytes = tiny.Segment(index, residency: null, keepAfter: false, cancel: cancel);
        return (bytes, counter.Events);
    }

    private static List<byte[]> KeptChain(MiniMaxH3TinyPipeline tiny)
    {
        using MiniMaxH3ChainResidency residency = tiny.Pipeline.BeginChainResidency(_ => long.MaxValue);
        return tiny.Chain(2, residency);
    }

    private static byte[] DecodeBytes(MiniMaxH3VideoVaeDecoder decoder, IBackend backend, Tensor latent, CancellationToken cancel)
    {
        using Tensor pixels = decoder.Decode(backend, latent, cancel: cancel);
        return pixels.AsSpan<byte>().ToArray();
    }

    private static byte[] EncodeBytes(MiniMaxH3TextEncoder encoder, IBackend backend,
        MiniMaxH3TextEncoding.Encoded presentation, CancellationToken cancel)
    {
        MiniMaxH3TextEncoder.Result result = encoder.Encode(backend, presentation, null, cancel);
        using Tensor states = result.HiddenStates;
        return states.AsSpan<byte>().ToArray();
    }

    /// <summary>A probe that cancels <paramref name="source"/> at its <paramref name="n"/>th event instead of failing it.</summary>
    private static TensorFaultProbe CancelAt(int n, CancellationTokenSource source)
    {
        int seen = 0;
        return new TensorFaultProbe
        {
            FailWhen = (_, _) =>
            {
                if (++seen == n)
                {
                    source.Cancel();
                }
                return false;
            },
        };
    }

    /// <summary>Runs <paramref name="run"/> once per cancel point over <paramref name="events"/> events; <paramref name="run"/>
    /// releases whatever it returns.</summary>
    private static Sweep SweepCancels(int events, Action<CancellationToken> run)
    {
        Sweep sweep = new();
        int stride = Math.Max(1, events / MaxCancelPoints);
        for (int n = 1; n <= events; n += stride)
        {
            using CancellationTokenSource source = new();
            using TensorFaultProbe probe = CancelAt(n, source);
            Exception? error = Record.Exception(() => run(source.Token));
            if (!source.IsCancellationRequested)
            {
                continue;
            }
            sweep.Points++;
            sweep.MaxAfter = Math.Max(sweep.MaxAfter, probe.Events - n);
            if (error is OperationCanceledException)
            {
                sweep.Cancelled++;
            }
            else if (error is not null)
            {
                sweep.Failures.Add($"event {n}: {error.GetType().Name}: {error.Message}");
            }
            sweep.Failures.AddRange(probe.Leaks().Select(leak => $"event {n}: {leak}"));
        }
        return sweep;
    }

    /// <summary>What a cancel sweep saw: how many points stopped by cancellation, the most events any cancel let run, and
    /// every other failure or leak.</summary>
    private sealed class Sweep
    {
        public int Points { get; set; }

        public int Cancelled { get; set; }

        public int MaxAfter { get; set; }

        public List<string> Failures { get; } = [];

        public string Describe() => $"{Points} cancel points, {Cancelled} stopped by cancellation, at most {MaxAfter} events after a cancel.";

        public void AssertClean() =>
            Assert.True(Failures.Count == 0, $"{Failures.Count} problems:{Environment.NewLine}{string.Join(Environment.NewLine, Failures.Take(40))}");
    }
}

/// <summary>A cancel mid-step on a CUDA device: once the cancelled segment has unwound, a sync, a drain of the pending frees
/// and a pool trim bring the allocator's activation and pool bytes back to their values before the request, and no DiT weight
/// is left resident.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3CancellationGpuTests
{
    /// <summary>How far free VRAM may fall between the snapshot before the request and the settled state after it.</summary>
    private const long FreeVramSlackBytes = 64L << 20;

    [CudaDeviceFact]
    public void AMidBlockCancelReturnsTheAllocatorToItsStateBeforeTheRequest()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using MiniMaxH3TinyPipeline tiny = new(cuda);
        Tensor probeWeight = tiny.Transformer.EnumerateWeights().First();
        byte[] expected = tiny.Segment(0, residency: null, keepAfter: false);
        DeviceMemoryUsage before = Settled(cuda);
        Assert.True(before.PoolUsedBytes >= 0 && before.ActivationBytes >= 0, $"the allocator figures are unavailable: {before.Describe()}");

        using CancellationTokenSource source = new();
        int hits = 0;
        using (TensorFaultProbe probe = new()
        {
            FailWhen = (creation, _) =>
            {
                if (creation && !source.IsCancellationRequested
                    && new StackTrace(false).ToString().Contains("MiniMaxH3Transformer.ForwardNamedBlock", StringComparison.Ordinal)
                    && ++hits == 3)
                {
                    source.Cancel();
                }
                return false;
            },
        })
        {
            Assert.Throws<OperationCanceledException>(() => tiny.Segment(0, residency: null, keepAfter: false, cancel: source.Token));
            List<string> leaks = probe.Leaks();
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
        }

        Assert.False(cuda.IsWeightResident(probeWeight));
        DeviceMemoryUsage after = Settled(cuda);
        Assert.True(after.ActivationBytes == before.ActivationBytes && after.PoolUsedBytes == before.PoolUsedBytes
            && after.FreeBytes >= before.FreeBytes - FreeVramSlackBytes,
            $"before: {before.Describe()}; after: {after.Describe()}");
        // The cancelled request left nothing that changes the next one.
        Assert.Equal(expected, tiny.Segment(0, residency: null, keepAfter: false));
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
