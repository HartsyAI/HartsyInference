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
using HartsyInference.Diffusion.Tests;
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

    /// <summary>Each decoder's weights are on the device only while that decoder decodes, never during a denoise step or the other decoder's call,
    /// and a round that decodes nothing (block 0's, which only queues) places nothing. Auto-promotion is off for the whole run and back after it.</summary>
    [Fact]
    public async Task EachDecodersWeightsAreOnTheDeviceOnlyWhileItDecodes()
    {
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
    /// recovery (and the pipeline's own DiT release) still runs.</summary>
    [Fact]
    public async Task AFailedReleaseAfterAFailedDecodeDoesNotHideTheDecodesError()
    {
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
            $"{width}x{height}: rows {input.CacheRows}; {plan.Describe(plan.PlacesCodecs(reading.FreeBytes))}; available {reading.FreeBytes / 1e9:F2} GB, "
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

    /// <summary>A causal run folder of one block at the release's widths, as <c>make_duo_run.py</c> writes it: 64 shared and 16 body Intent rows,
    /// <c>(H/32)·(W/32)</c> reference rows and five times that of video noise, 58 audio rows.</summary>
    private static void WriteSizedRun(string folder, int width, int height, MiniMaxH3Config config)
    {
        Directory.CreateDirectory(folder);
        int tokens = (height / 32) * (width / 32);
        void Write(string name, long values) => File.WriteAllBytes(Path.Combine(folder, name), new byte[values * sizeof(float)]);
        Write("shared.bin", 64L * config.TextDim);
        Write("reference.bin", (long)tokens * config.VideoPatchDim);
        Write("body0.bin", 16L * config.TextDim);
        Write("video0.bin", 5L * tokens * config.VideoPatchDim);
        Write("audio0.bin", 58L * AudioWidth);
        File.WriteAllText(Path.Combine(folder, "manifest.json"),
            """{ "steps": 2, "shift": 1.0, "sharedText": "shared.bin", "referenceVideo": "reference.bin", "blocks": [ { "bodyText": "body0.bin", "noiseVideo": "video0.bin", "noiseAudio": "audio0.bin" } ] }""");
    }

    private DuoRecipePipeline Build(Device device, Func<Exception>? failVideo = null) => new DuoRecipe().Build(
        new RecipeContext { CheckpointPath = _release.Release, Backend = device.Backend },
        (_, _) => DuoReleaseFixture.Codecs() with
        {
            Video = backend => new DuoVideoStreamDecoder(backend, window =>
            {
                device.Log("decode video");
                return failVideo is null ? DuoReleaseFixture.Video(window) : throw failVideo();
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
