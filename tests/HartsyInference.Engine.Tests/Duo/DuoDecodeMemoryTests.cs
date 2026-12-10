using System.Globalization;
using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Tests.Shared;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Duo;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Where a Duo run's device memory goes. Whole runs of the tiny synthetic release compute on the CPU behind a device that keeps books of
/// placed weights and a pool: the codec weights are on the device only while they decode, a streamed DiT's weights and the pool are cleared before
/// they come in, and a run whose plan does not fit is refused before any work. The plan arithmetic is also checked for the released model's
/// sizes against the RTX 4090 reading of the run that ran out of memory; that is derived from the code and one reading, not measured.</summary>
public sealed class DuoDecodeMemoryTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>The width of the run folder's audio rows (the model's audio latents).</summary>
    private const int AudioWidth = 32;

    /// <summary>The released video VAE decoder's F32 weights: 2,423,532,544 <c>decoder.*</c> values in the Duo 1.0 release's
    /// <c>codec/video_vae/model.safetensors</c> header.</summary>
    private const long VideoDecoderBytes = 2_423_532_544L * sizeof(float);

    /// <summary>Free bytes the RTX 4090 reported at the denoise start of the 640x832 run (13.45 GB, with both codecs placed; engine main cd1651d31).
    /// Without the codecs it had at least this and the video decoder's bytes.</summary>
    private const long FreeWithCodecs = 13_450_000_000L;

    /// <summary>The largest released codec weight: <c>decoder.transformer_blocks.N.ff.w1</c>, [16384, 2048] F32.</summary>
    private const long LargestCodecWeightBytes = 16384L * 2048 * sizeof(float);

    /// <summary>The released audio VAE file, <c>codec/audio_vae/diffusion_pytorch_model.safetensors</c> (Hugging Face listing, 2026-12-09): an upper
    /// bound on the audio decoder's weights.</summary>
    private const long AudioCodecFileBytes = 605_429_340L;

    /// <summary>What Duo had in hand on the G2 box run (RTX 4090, <c>adfb3a57</c>, distilled, 320x384, window 51) at a video decode with the full
    /// history: free 5,628 MiB, pool reserved 7,584 MiB, weights 9,245 MiB (the placed video decoder), of 24,082 MiB. Everything the run held
    /// counts, so this is the memory available when a run opens on that card.</summary>
    private const long G2AvailableAtOpen = (5_628L + 7_584 + 9_245) << 20;

    private readonly DuoReleaseFixture _release = new();
    private readonly CpuBackend _cpu = new();
    private readonly Tensor _videoWeight = new(new TensorShape(1024L), DType.F32);
    private readonly Tensor _audioWeight = new(new TensorShape(256L), DType.F32);
    private readonly ITestOutputHelper _output = output;

    public void Dispose()
    {
        _videoWeight.Dispose();
        _audioWeight.Dispose();
        _cpu.Dispose();
        _release.Dispose();
    }

    /// <summary>Placed per call (<see cref="EngineKnobs.DuoDecoderPlacement"/>), each decoder's weights are on the device only while that decoder
    /// decodes, never during a denoise step or the other decoder's call, and a round that decodes nothing (block 0's, which only queues) places
    /// nothing. Auto-promotion is off for the whole run and back after it.</summary>
    [Fact]
    public async Task EachDecodersWeightsAreOnTheDeviceOnlyWhileItDecodes()
    {
        using IDisposable perCall = Placement("per-call");
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        pipeline.Generate(request, settings, new Immediate(p => device.Log($"step {p.Step}")), default);

        List<Event> events = device.Events;
        Assert.Equal(2 * DuoReleaseFixture.Steps, events.Count(e => e.Kind.StartsWith("step", StringComparison.Ordinal)));
        Assert.All(events.Where(e => e.Kind.StartsWith("step", StringComparison.Ordinal)), e => Assert.False(e.VideoPlaced || e.AudioPlaced, e.Kind));
        Assert.All(events.Where(e => e.Kind == "decode video"), e => Assert.True(e.VideoPlaced && !e.AudioPlaced));
        Assert.All(events.Where(e => e.Kind == "decode audio"), e => Assert.True(e.AudioPlaced && !e.VideoPlaced));
        foreach (string kind in new[] { "video", "audio" })
        {
            // One decode after block 1 and one at the end; block 0's round queues and places nothing.
            Assert.Equal(DuoReleaseFixture.Blocks, events.Count(e => e.Kind == $"decode {kind}"));
            Assert.Equal(DuoReleaseFixture.Blocks, events.Count(e => e.Kind == $"place {kind}"));
        }
        for (int i = 0; i < events.Count; i++)
        {
            if (events[i].Kind.StartsWith("place ", StringComparison.Ordinal))
            {
                // A placement follows the streamed DiT's free and a trim; its release is followed by a trim.
                Assert.Equal(["free dit", "trim"], [events[i - 2].Kind, events[i - 1].Kind]);
                Assert.Equal(0, events[i - 1].PoolBytes);
                int release = events.FindIndex(i, e => e.Kind == $"free {events[i].Kind[6..]}");
                Assert.Equal("trim", events[release + 1].Kind);
            }
        }
        Assert.All(events, e => Assert.True(e.NoAutopromote, $"{e.Kind}: auto-promotion on"));
        Assert.False(EngineKnobs.NoAutopromote.Value);
        Assert.Equal(0, device.ResidentBytes);
    }

    [Fact]
    public async Task ARunWhosePeakPassesTheFreeMemoryIsRefusedBeforeAnyWork()
    {
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { Capacity = 1L << 20 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        ArgumentException error = Assert.Throws<ArgumentException>(
            () => pipeline.Generate(request, settings, new Immediate(p => device.Log($"step {p.Step}")), default));

        Assert.Contains("needs about", error.Message, StringComparison.Ordinal);
        Assert.Contains(DuoRecipePipeline.WindowFramesKey, error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(device.Events, e => e.Kind.StartsWith("step", StringComparison.Ordinal) || e.Kind.StartsWith("place", StringComparison.Ordinal));
    }

    /// <summary>Codecs whose placement runs out of memory decode with their weights uploaded per call, are not placed again in the run (the retry
    /// would fail the same way after another full read), and still leave the device afterwards.</summary>
    [Fact]
    public async Task CodecsThatDoNotFitDecodeUnplacedAndAreFreedAfterEachCall()
    {
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1, RefuseCodecs = true };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        VideoGenerationResult result = pipeline.Generate(request, settings, null, default);

        Assert.Equal(DuoReleaseFixture.Frames, result.Frames.Count);
        Assert.All(device.Events.Where(e => e.Kind.StartsWith("decode", StringComparison.Ordinal)), e => Assert.False(e.VideoPlaced || e.AudioPlaced));
        Assert.Equal(1, device.Events.Count(e => e.Kind == "place video"));
        Assert.Equal(1, device.Events.Count(e => e.Kind == "place audio"));
        // The refused placement frees what it uploaded, and each call's end frees the weights by name.
        Assert.True(device.Events.Count(e => e.Kind == "free video") >= DuoReleaseFixture.Blocks + 1);
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>A run whose plan keeps the video decoder resident places it at its first decode and keeps it through the denoise steps and the
    /// decodes that follow: one placement for the run. The audio decoder is still placed per call, and both leave the device after the run. The
    /// device is the CPU's, so <c>vram.duoDecoderPlacement=resident</c> allows what auto chooses only on CUDA.</summary>
    [Fact]
    public async Task ARunThatFitsPlacesTheVideoDecoderOnceForTheRun()
    {
        using IDisposable resident = Placement("resident");
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = ThreeBlocks();
        VideoEffectiveSettings settings = await Settings(request);
        Assert.Equal(DuoDecoderPlacement.Resident, pipeline.MemoryPlan(request, settings).Decide(device.Capacity, true, "", Streamed).Placement);

        pipeline.Generate(request, settings, new Immediate(p => device.Log($"step {p.Step}")), default);

        List<Event> events = device.Events;
        Assert.Equal(1, pipeline.VideoDecoderPlacements);
        Assert.Equal(1, events.Count(e => e.Kind == "place video"));
        Assert.Equal(3, events.Count(e => e.Kind == "decode video"));
        Assert.Equal(3, events.Count(e => e.Kind == "place audio"));
        int placed = events.FindIndex(e => e.Kind == "place video");
        int freed = events.FindIndex(placed, e => e.Kind == "free video");
        List<Event> kept = events.GetRange(placed + 1, freed - placed - 1);
        // Block 2's denoise steps, the audio decodes and the later video decodes all run beside the resident decoder.
        Assert.Contains(kept, e => e.Kind.StartsWith("step", StringComparison.Ordinal));
        Assert.All(kept, e => Assert.True(e.VideoPlaced, e.Kind));
        Assert.Equal(3, kept.Count(e => e.Kind == "decode video"));
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>The video decoder is placed for each decode call and freed after it when the resident decoder does not fit but a placed decode does
    /// (<c>too-small</c>, with resident allowed), when <c>vram.duoDecoderPlacement=per-call</c> forces it, and by default on a backend other than
    /// CUDA however much memory it reports (<c>auto</c>; the test device is the CPU's).</summary>
    [Theory]
    [InlineData("too-small")]
    [InlineData("per-call")]
    [InlineData("auto")]
    public async Task ARunThatDoesNotKeepTheDecoderPlacesItOncePerDecodeCall(string mode)
    {
        VideoRequest request = ThreeBlocks();
        VideoEffectiveSettings settings = await Settings(request);
        long capacity = 1L << 40;
        if (mode == "too-small")
        {
            using DuoRecipePipeline probe = Build(new Device(_cpu, _videoWeight, _audioWeight));
            DuoMemoryPlan plan = probe.MemoryPlan(request, settings);
            capacity = plan.PlacedDecodePeakBytes + DuoMemoryPlan.PlacementMarginBytes;
            Assert.Equal(DuoDecoderPlacement.PerCall, plan.Decide(capacity, true, "", Streamed).Placement);
        }
        using IDisposable? knob = mode switch { "too-small" => Placement("resident"), "per-call" => Placement("per-call"), _ => null };
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1, Capacity = capacity };
        using DuoRecipePipeline pipeline = Build(device);

        pipeline.Generate(request, settings, new Immediate(p => device.Log($"step {p.Step}")), default);

        int decodes = device.Events.Count(e => e.Kind == "decode video");
        Assert.Equal(3, decodes);
        Assert.Equal(decodes, pipeline.VideoDecoderPlacements);
        Assert.Equal(decodes, device.Events.Count(e => e.Kind == "place video"));
        Assert.All(device.Events.Where(e => e.Kind.StartsWith("step", StringComparison.Ordinal)), e => Assert.False(e.VideoPlaced, e.Kind));
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>A block that runs out of device memory beside the resident video decoder does not end the run where the per-call route would
    /// have gone on: the decoder is released, the block is run again, and the rest of the run places it per call. The clip is the one a run
    /// without the failure gives, since a failed block commits nothing.</summary>
    [Fact]
    public async Task ABlockThatRunsOutBesideTheResidentDecoderReleasesItAndTheRunGoesOn()
    {
        using IDisposable resident = Placement("resident");
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = ThreeBlocks();
        VideoEffectiveSettings settings = await Settings(request);
        VideoGenerationResult clean = pipeline.Generate(request, settings, null, default);
        int before = pipeline.VideoDecoderPlacements;
        device.Events.Clear();
        bool failed = false;

        // Block 2's first step: the video decoder has been resident since the decode after block 1.
        List<int> steps = [];
        VideoGenerationResult result = pipeline.Generate(request, settings, new Immediate(p =>
        {
            device.Log($"step {p.Step}");
            steps.Add(p.Step);
            if (p.Step == 2 * DuoReleaseFixture.Steps + 1 && !failed)
            {
                Assert.True(device.Events[^1].VideoPlaced);
                failed = true;
                throw new OutOfVramException("refused by the test");
            }
        }), default);

        Assert.True(failed);
        AssertSameClip(clean, result);
        // The retried block reports only the steps it had not reported, so progress never goes back.
        Assert.Equal(Enumerable.Range(1, 3 * DuoReleaseFixture.Steps), steps);
        // Once resident, then one placement for each of the two decodes after block 2.
        Assert.Equal(3, pipeline.VideoDecoderPlacements - before);
        int released = device.Events.FindIndex(e => e.Kind == "free video");
        Assert.All(device.Events.Skip(released).Where(e => e.Kind.StartsWith("step", StringComparison.Ordinal)), e => Assert.False(e.VideoPlaced, e.Kind));
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>A decode that runs out of device memory with the video decoder resident is retried once without it, and the clip is the one a run
    /// without the failure gives: the stream decoder keeps its state when a call throws.</summary>
    [Fact]
    public async Task ADecodeThatRunsOutWithTheDecoderResidentIsRetriedPlacedPerCall()
    {
        using IDisposable resident = Placement("resident");
        int calls = 0;
        bool armed = false;
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device,
            failVideo: () => armed && ++calls == 2 ? new OutOfVramException("refused by the test") : null);
        VideoRequest request = ThreeBlocks();
        VideoEffectiveSettings settings = await Settings(request);
        VideoGenerationResult clean = pipeline.Generate(request, settings, null, default);
        int before = pipeline.VideoDecoderPlacements;
        armed = true;

        VideoGenerationResult result = pipeline.Generate(request, settings, null, default);

        Assert.Equal(2 + 1 + 1, calls);
        AssertSameClip(clean, result);
        // Placed once for the run; the second decode ran out, released it, and its retry and the last decode placed it per call.
        Assert.Equal(3, pipeline.VideoDecoderPlacements - before);
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>A decode that runs out again after the resident decoder was released is an error, as on the per-call route: the retry is once.</summary>
    [Fact]
    public async Task ASecondOutOfMemoryAfterTheReleaseIsAnError()
    {
        using IDisposable resident = Placement("resident");
        int calls = 0;
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device,
            failVideo: () => ++calls is 2 or 3 ? new OutOfVramException($"refused by the test ({calls})") : null);
        VideoRequest request = ThreeBlocks();
        VideoEffectiveSettings settings = await Settings(request);

        OutOfVramException error = Assert.Throws<OutOfVramException>(() => pipeline.Generate(request, settings, null, default));

        Assert.Contains("(3)", error.Message, StringComparison.Ordinal);
        Assert.Equal(3, calls);
        Assert.Contains(device.Events, e => e.Kind == "free video");
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>An out-of-memory error before the first video decode placed the decoder leaves the run's decision as it was: there is nothing to
    /// release, so the error surfaces, and a later run still keeps the decoder resident.</summary>
    [Fact]
    public async Task AnOutOfMemoryBeforeThePlacementIsAnErrorAndKeepsTheDecision()
    {
        using IDisposable resident = Placement("resident");
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = ThreeBlocks();
        VideoEffectiveSettings settings = await Settings(request);

        Assert.Throws<OutOfVramException>(() => pipeline.Generate(request, settings, new Immediate(p =>
        {
            if (p.Step == 1)
            {
                throw new OutOfVramException("refused by the test");
            }
        }), default));
        Assert.Equal(0, pipeline.VideoDecoderPlacements);
        Assert.DoesNotContain(device.Events, e => e.Kind == "place video");

        pipeline.Generate(request, settings, null, default);
        Assert.Equal(1, pipeline.VideoDecoderPlacements);
    }

    /// <summary>A decode that throws leaves no codec weight on the device, also when the profile keeps models resident.</summary>
    [Fact]
    public async Task ADecodeThatThrowsLeavesNoCodecWeightsEvenWhenModelsAreKept()
    {
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device, failVideo: () => new InvalidOperationException("decode failed"));
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);
        using IDisposable keeping = KnobProfile.Create("duo-keep").With(EngineKnobs.KeepModels, true).Push();

        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => pipeline.Generate(request, settings, null, default));

        Assert.Equal("decode failed", error.Message);
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>When the decode runs out of memory and releasing its weights fails too, the out-of-memory error is what the caller sees, so the engine's
    /// recovery (and the pipeline's own DiT release) still runs: per call, and with the decoder resident, where the fallback's release is refused.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AFailedReleaseAfterAFailedDecodeDoesNotHideTheDecodesError(bool resident)
    {
        using IDisposable? knob = resident ? Placement("resident") : null;
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { FitTestFree = 1, RefuseOneCodecFree = true };
        using DuoRecipePipeline pipeline = Build(device, failVideo: () => new OutOfVramException("decode ran out"));
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        OutOfVramException error = Assert.Throws<OutOfVramException>(() => pipeline.Generate(request, settings, null, default));

        Assert.Contains("decode ran out", error.Message, StringComparison.Ordinal);
        Assert.Contains(device.Events, e => e.Kind == "refused free");
        Assert.Equal(0, device.ResidentBytes);
    }

    /// <summary>A service-bound request is planned before the merge: the distilled LoRA here fails the merge with another error, so a memory
    /// refusal that arrives instead was made before it, without a load's worth of work.</summary>
    [Fact]
    public async Task AServiceBoundRunThatDoesNotFitIsRefusedBeforeTheMerge()
    {
        File.Delete(Path.Combine(_release.Release, "realization", "complete.json"));
        DuoReleaseFixture.WriteLora(_release.Dcp, "models.generator.");
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "duo-v1-causal", Modality = Modality.Video, LocalPath = _release.Release };
        VideoPlan plan = await engine.VideoPlanning.PlanAsync(spec, Request());
        Device device = new Device(_cpu, _videoWeight, _audioWeight) { Capacity = 1L << 20 };

        ArgumentException error = Assert.Throws<ArgumentException>(() => new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = device.Backend, VideoPlan = plan },
            (_, _) => DuoReleaseFixture.Codecs() with { VideoWeights = () => [_videoWeight], AudioWeights = () => [_audioWeight] }));

        Assert.Contains("needs about", error.Message, StringComparison.Ordinal);
        Assert.Empty(device.Events);
    }

    /// <summary>The released model (50 blocks of 56 heads of 128, F32 history), one 17-frame block with a 34-frame window, on the 4090 reading, which
    /// had 13.45 GB free beside both codecs. A decode places its decoder's weights when history, weights, scratch and headroom fit with the placement
    /// margin to spare (640x832 ran placed on the 4090; 640x1024's placement failed there); otherwise it uploads them per operation, and only a run
    /// that does not fit that way either is refused. The history rows are <c>reference + 64 shared + one
    /// block</c>, as a run folder made by <c>make_duo_run.py</c> gives them. Derived from the code and one reading, not measured.</summary>
    [Theory]
    [InlineData(320, 384, 842, "placed")]
    [InlineData(448, 640, 1802, "placed")]
    [InlineData(640, 832, 3242, "placed")]
    [InlineData(640, 1024, 3962, "streamed")]
    [InlineData(640, 1280, 4922, "streamed")]
    [InlineData(1024, 1280, 7802, "refused")]
    public async Task TheReleasedModelPlansOnThe4090Reading(int width, int height, int rows, string decode)
    {
        MiniMaxH3Config config = new() { HasAudio = true };
        MiniMaxH3VideoVaeConfig vae = new();
        // The release's decoder: decoder.transformer_blocks.0.ff.w1 is [16384, 2048] (gate and up of 8192) in 36 blocks.
        Assert.Equal((2048, 8192, 36), (vae.Dim, vae.FfnInner, vae.NumLayers));
        using MiniMaxH3VideoVaeDecoder decoder = new(vae);
        string folder = Path.Combine(_release.Root, $"run-{width}x{height}");
        WriteSizedRun(folder, width, height, config);
        VideoRequest request = new()
        {
            Prompt = "", Width = width, Height = height, Frames = 17, Steps = 2, Seed = 1,
            Extra = new Dictionary<string, object> { [DuoRecipePipeline.RunFolderKey] = folder, [DuoRecipePipeline.WindowFramesKey] = 34 },
        };
        DuoRunInput input = DuoRunInput.Read(request, await Settings(request), config);

        DuoMemoryPlan plan = DuoMemoryPlan.For(input, config, VideoDecoderBytes, LargestCodecWeightBytes, DuoRecipe.DecodeBytes(decoder, width, height),
            backend: null);
        DeviceMemoryUsage reading = new(FreeWithCodecs + VideoDecoderBytes, 25_252_000_000L, -1, -1, -1, -1);
        _output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{width}x{height}: rows {input.CacheRows}; {plan.Describe(plan.PerCall(reading.FreeBytes, "the decision this reading pinned"))}; available {reading.FreeBytes / 1e9:F2} GB, "
            + $"placed decode margin {(reading.FreeBytes - plan.PlacedDecodePeakBytes - DuoMemoryPlan.PlacementMarginBytes) / 1e9:F2} GB after the "
            + $"placement margin, streamed decode margin {(reading.FreeBytes - plan.StreamedDecodePeakBytes) / 1e9:F2} GB, denoise margin {(reading.FreeBytes - plan.DenoisePeakBytes) / 1e9:F2} GB"));

        Assert.Equal(rows, input.CacheRows);
        Assert.Equal(rows * 50L * 2 * 56 * 128 * sizeof(float), plan.HistoryBytes);
        if (decode == "refused")
        {
            ArgumentException error = Assert.Throws<ArgumentException>(() => plan.RequireFits(reading, width, height));
            Assert.Contains($"Duo at {width}x{height} needs about", error.Message, StringComparison.Ordinal);
        }
        else
        {
            Assert.Equal(decode == "placed", plan.RequireFits(reading, width, height));
        }
    }

    /// <summary>The released model at the window G2 ran (51 frames, three blocks of history) against the memory G2 had on the 4090, with the DiT
    /// streamed as it was there (its largest weight's upload counted, bounded by <see cref="DitUploadBound"/>): 320x384 keeps
    /// the video decoder resident for the run; at 448x640 not even a placed decode fits, so its decodes upload the weights per operation.
    /// Computed from the code and one reading, not measured.</summary>
    [Theory]
    [InlineData(320, 384, 2158, "resident")]
    [InlineData(448, 640, 4718, "uploaded")]
    public async Task TheReleasedModelKeepsTheDecoderResidentOnlyWhereItFitsTheG2Reading(int width, int height, int rows, string expected)
    {
        MiniMaxH3Config config = new() { HasAudio = true };
        using MiniMaxH3VideoVaeDecoder decoder = new(new MiniMaxH3VideoVaeConfig());
        string folder = Path.Combine(_release.Root, $"g2-{width}x{height}");
        WriteSizedRun(folder, width, height, config, blocks: 3);
        VideoRequest request = new()
        {
            Prompt = "", Width = width, Height = height, Frames = 51, Steps = 2, Seed = 1,
            Extra = new Dictionary<string, object> { [DuoRecipePipeline.RunFolderKey] = folder, [DuoRecipePipeline.WindowFramesKey] = 51 },
        };
        DuoRunInput input = DuoRunInput.Read(request, await Settings(request), config);

        DuoMemoryPlan plan = DuoMemoryPlan.For(input, config, VideoDecoderBytes, LargestCodecWeightBytes, DuoRecipe.DecodeBytes(decoder, width, height),
            backend: null) with { OtherCodecBytes = AudioCodecFileBytes, StreamedDitUploadBytes = DitUploadBound(config) };
        DuoDecoderDecision decision = plan.Decide(G2AvailableAtOpen, residentAllowed: true, "", Streamed);
        DuoDecoderPlacement placement = decision.Placement;
        _output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{width}x{height}: rows {input.CacheRows}; {plan.Describe(decision)}; resident terms: denoise beside the "
            + $"decoder {(plan.DenoisePeakBytes + plan.CodecBytes) / 1e9:F2} GB, decode beside the audio decoder "
            + $"{(plan.PlacedDecodePeakBytes + plan.OtherCodecBytes) / 1e9:F2} GB; spare after the margin "
            + $"{(G2AvailableAtOpen - plan.ResidentPeakBytes - plan.StreamedDitUploadBytes - DuoMemoryPlan.PlacementMarginBytes) / 1e9:F2} GB"));

        Assert.Equal(rows, input.CacheRows);
        Assert.Equal(expected == "resident" ? DuoDecoderPlacement.Resident : DuoDecoderPlacement.Streamed, placement);
    }

    /// <summary>A causal run folder of one block at the release's widths, as <c>make_duo_run.py</c> writes it: 64 shared and 16 body Intent rows,
    /// <c>(H/32)·(W/32)</c> reference rows and five times that of video noise, 58 audio rows.</summary>
    private static void WriteSizedRun(string folder, int width, int height, MiniMaxH3Config config, int blocks = 1)
    {
        Directory.CreateDirectory(folder);
        int tokens = (height / 32) * (width / 32);
        void Write(string name, long values) => File.WriteAllBytes(Path.Combine(folder, name), new byte[values * sizeof(float)]);
        Write("shared.bin", 64L * config.TextDim);
        Write("reference.bin", (long)tokens * config.VideoPatchDim);
        Write("body0.bin", 16L * config.TextDim);
        Write("video0.bin", 5L * tokens * config.VideoPatchDim);
        Write("audio0.bin", 58L * AudioWidth);
        string block = """{ "bodyText": "body0.bin", "noiseVideo": "video0.bin", "noiseAudio": "audio0.bin" }""";
        File.WriteAllText(Path.Combine(folder, "manifest.json"),
            """{ "steps": 2, "shift": 1.0, "sharedText": "shared.bin", "referenceVideo": "reference.bin", "blocks": [ """
            + string.Join(", ", Enumerable.Repeat(block, blocks)) + " ] }");
    }

    private DuoRecipePipeline Build(Device device, Func<Exception?>? failVideo = null) => new DuoRecipe().Build(
        new RecipeContext { CheckpointPath = _release.Release, Backend = device.Backend },
        (_, _) => DuoReleaseFixture.Codecs() with
        {
            Video = backend => new DuoVideoStreamDecoder(backend, window =>
            {
                device.Log("decode video");
                return failVideo?.Invoke() is Exception error ? throw error : DuoReleaseFixture.Video(window);
            }),
            Audio = backend => new DuoAudioStreamDecoder(backend, window =>
                {
                    device.Log("decode audio");
                    return DuoReleaseFixture.Audio(window);
                }, AudioWidth, DuoCodecSpec.AudioHop, DuoCodecSpec.Get("duo_5_17").AudioLatents, lookaheadSteps: 0, contextSteps: 0),
            VideoWeights = () => [_videoWeight],
            AudioWeights = () => [_audioWeight],
        });

    private VideoRequest Request() => new()
    {
        Prompt = "", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Frames = DuoReleaseFixture.Frames,
        Steps = DuoReleaseFixture.Steps, Seed = 1,
        Extra = new Dictionary<string, object> { [DuoRecipePipeline.RunFolderKey] = _release.RunFolder },
    };

    /// <summary>A three-block run, so a denoise follows the first video decode.</summary>
    private VideoRequest ThreeBlocks()
    {
        string folder = Path.Combine(_release.Root, "three-blocks");
        if (!Directory.Exists(folder))
        {
            DuoReleaseFixture.WriteRun(folder, distilled: false, blocks: 3);
        }
        return Request() with { Frames = 51, Extra = new Dictionary<string, object> { [DuoRecipePipeline.RunFolderKey] = folder } };
    }

    private static IDisposable Placement(string mode) =>
        KnobProfile.Create("duo-decoder-placement").With(EngineKnobs.DuoDecoderPlacement, mode).Push();

    /// <summary>A DiT that streams, whatever the peak.</summary>
    private static bool Streamed(long peak) => false;

    /// <summary>An upper bound on the released DiT's largest weight: a fused gate and up projection, <c>[2 · FFN, hidden]</c>, in F32.</summary>
    private static long DitUploadBound(MiniMaxH3Config config) => 2L * config.FfnHiddenSize * config.HiddenSize * sizeof(float);

    /// <summary>Every frame and both soundtrack channels, bit for bit.</summary>
    private static void AssertSameClip(VideoGenerationResult expected, VideoGenerationResult actual)
    {
        Assert.Equal(expected.Frames.Count, actual.Frames.Count);
        for (int i = 0; i < expected.Frames.Count; i++)
        {
            Assert.Equal(expected.Frames[i].Rgb, actual.Frames[i].Rgb);
        }
        Assert.Equal(expected.Audio!.Channels.Length, actual.Audio!.Channels.Length);
        for (int c = 0; c < expected.Audio.Channels.Length; c++)
        {
            Assert.Equal(expected.Audio.Channels[c], actual.Audio.Channels[c]);
        }
    }

    private static async Task<VideoEffectiveSettings> Settings(VideoRequest request)
    {
        DuoRecipe recipe = new();
        ModelSpec spec = new() { Requested = "duo-v1-causal", Modality = Modality.Video };
        VideoPlan plan = await VideoProfileResolver.ResolveAsync(spec, request,
            VideoRecipeDeclaration.For(recipe, "duo-v1-causal", null, recipe.Supports), default);
        return plan.EffectiveSettings;
    }

    private sealed record Event(string Kind, bool VideoPlaced, bool AudioPlaced, long PoolBytes, bool NoAutopromote);

    private sealed class Immediate(Action<StepPreview> report) : IProgress<StepPreview>
    {
        public void Report(StepPreview value) => report(value);
    }

    /// <summary>Weights count against the capacity while placed; a freed weight's bytes go to the pool, which counts as used until it is trimmed (as
    /// <c>cuMemGetInfo</c> counts a stream-ordered pool's reserve). The compute is the CPU backend's.</summary>
    private sealed class Device
    {
        private readonly Dictionary<Tensor, long> _placed = new(ReferenceEqualityComparer.Instance);
        private readonly Tensor _video;
        private readonly Tensor _audio;
        private bool _refusedFree;

        public Device(CpuBackend inner, Tensor video, Tensor audio)
        {
            _video = video;
            _audio = audio;
            IBackend books = DispatchProxy.Create<IBackend, Proxy>();
            ((Proxy)(object)books).Device = this;
            Backend = ForwardingBackend.Create(inner, intercept: books, intercepted: Proxy.Members);
        }

        public IBackend Backend { get; }

        public long Capacity { get; init; } = 1L << 40;

        /// <summary>What the DiT fit test (<see cref="IBackend.GetVramInfo"/>) reads; null reads the books.</summary>
        public long? FitTestFree { get; init; }

        /// <summary>A placement that includes a codec weight runs out of memory.</summary>
        public bool RefuseCodecs { get; init; }

        /// <summary>The first free of a codec weight is refused, as by a backend that takes no new ops.</summary>
        public bool RefuseOneCodecFree { get; init; }

        public long ResidentBytes { get; private set; }

        public long PoolBytes { get; private set; }

        public long FreeBytes => Capacity - ResidentBytes - PoolBytes;

        public List<Event> Events { get; } = [];

        public void Log(string kind) =>
            Events.Add(new Event(kind, _placed.ContainsKey(_video), _placed.ContainsKey(_audio), PoolBytes, EngineKnobs.NoAutopromote.Value));

        public void Place(IEnumerable<Tensor> weights)
        {
            Tensor[] all = [.. weights];
            Log($"place {Name(all)}");
            if (RefuseCodecs && (all.Contains(_video) || all.Contains(_audio)))
            {
                throw new OutOfVramException("refused by the test");
            }
            foreach (Tensor weight in all)
            {
                long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
                if (_placed.TryAdd(weight, bytes))
                {
                    ResidentBytes += bytes;
                }
            }
        }

        public void Free(IEnumerable<Tensor> weights)
        {
            Tensor[] all = [.. weights];
            if (RefuseOneCodecFree && !_refusedFree && (all.Contains(_video) || all.Contains(_audio)))
            {
                _refusedFree = true;
                Log("refused free");
                throw new ObjectDisposedException("device");
            }
            Log($"free {Name(all)}");
            foreach (Tensor weight in all)
            {
                if (_placed.Remove(weight, out long bytes))
                {
                    ResidentBytes -= bytes;
                    PoolBytes += bytes;
                }
            }
        }

        public void Trim()
        {
            PoolBytes = 0;
            Log("trim");
        }

        private string Name(Tensor[] weights) =>
            weights.Contains(_video) ? "video" : weights.Contains(_audio) ? "audio" : weights.Length > 1 ? "dit" : "other";

        public class Proxy : DispatchProxy
        {
            internal static readonly IReadOnlySet<string> Members = new HashSet<string>(StringComparer.Ordinal)
            {
                "GetVramInfo", "GetDeviceMemoryUsage", "PreloadWeights", "FreeWeights", "TrimMemoryPool",
            };

            internal object? Device { get; set; }

            protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
            {
                Device device = (Device)Device!;
                switch (targetMethod!.Name)
                {
                    case "GetVramInfo":
                        return (device.FitTestFree ?? device.FreeBytes, device.Capacity);
                    case "GetDeviceMemoryUsage":
                        return new DeviceMemoryUsage(device.FreeBytes, device.Capacity, device.PoolBytes, 0, device.ResidentBytes, 0);
                    case "PreloadWeights":
                        device.Place((IEnumerable<Tensor>)args![0]!);
                        return null;
                    case "FreeWeights":
                        device.Free((IEnumerable<Tensor>)args![0]!);
                        return null;
                    case "TrimMemoryPool":
                        device.Trim();
                        return null;
                    default:
                        throw new NotSupportedException($"{targetMethod.Name} is forwarded to the CPU backend, not served here.");
                }
            }
        }
    }
}
