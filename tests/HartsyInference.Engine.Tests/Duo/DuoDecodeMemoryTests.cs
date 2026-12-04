using System.Globalization;
using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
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

    private readonly DuoReleaseFixture _release = new();
    private readonly CpuBackend _cpu = new();
    private readonly Tensor _codecWeight = new(new TensorShape(1024L), DType.F32);
    private readonly ITestOutputHelper _output = output;

    public void Dispose()
    {
        _codecWeight.Dispose();
        _cpu.Dispose();
        _release.Dispose();
    }

    [Fact]
    public async Task TheCodecsAreOnTheDeviceOnlyWhileTheyDecode()
    {
        Device device = new(_cpu, _codecWeight) { FitTestFree = 1 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        pipeline.Generate(request, settings, new Immediate(p => device.Log($"step {p.Step}")), default);

        List<Event> events = device.Events;
        Assert.Equal(2 * DuoReleaseFixture.Steps, events.Count(e => e.Kind.StartsWith("step", StringComparison.Ordinal)));
        Assert.All(events.Where(e => e.Kind.StartsWith("step", StringComparison.Ordinal)), e => Assert.False(e.CodecPlaced, $"{e.Kind}: codecs placed"));
        Assert.Equal(DuoReleaseFixture.Blocks, events.Count(e => e.Kind == "decode video"));
        Assert.All(events.Where(e => e.Kind.StartsWith("decode", StringComparison.Ordinal)), e => Assert.True(e.CodecPlaced, $"{e.Kind}: codecs not placed"));
        // Each placement follows the streamed DiT's free and a trim, and its release is followed by a trim.
        int placements = 0;
        for (int i = 0; i < events.Count; i++)
        {
            if (events[i].Kind == "place codecs")
            {
                placements++;
                Assert.Equal(["free dit", "trim"], [events[i - 2].Kind, events[i - 1].Kind]);
                Assert.Equal(0, events[i - 1].PoolBytes);
                int release = events.FindIndex(i, e => e.Kind == "free codecs");
                Assert.Equal("trim", events[release + 1].Kind);
            }
        }
        // One round of decodes after each block and one at the end.
        Assert.Equal(DuoReleaseFixture.Blocks + 1, placements);
        Assert.Equal(0, device.ResidentBytes);
    }

    [Fact]
    public async Task ARunWhosePeakPassesTheFreeMemoryIsRefusedBeforeAnyWork()
    {
        Device device = new(_cpu, _codecWeight) { Capacity = 1L << 20 };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        ArgumentException error = Assert.Throws<ArgumentException>(
            () => pipeline.Generate(request, settings, new Immediate(p => device.Log($"step {p.Step}")), default));

        Assert.Contains("needs about", error.Message, StringComparison.Ordinal);
        Assert.Contains(DuoRecipePipeline.WindowFramesKey, error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(device.Events, e => e.Kind.StartsWith("step", StringComparison.Ordinal) || e.Kind.StartsWith("place", StringComparison.Ordinal));
    }

    /// <summary>Codecs whose placement runs out of memory decode with their weights uploaded per call, and still leave the device afterwards.</summary>
    [Fact]
    public async Task CodecsThatDoNotFitDecodeUnplacedAndAreFreedAfterEachRound()
    {
        Device device = new(_cpu, _codecWeight) { FitTestFree = 1, RefuseCodecs = true };
        using DuoRecipePipeline pipeline = Build(device);
        VideoRequest request = Request();
        VideoEffectiveSettings settings = await Settings(request);

        VideoGenerationResult result = pipeline.Generate(request, settings, null, default);

        Assert.Equal(DuoReleaseFixture.Frames, result.Frames.Count);
        Assert.All(device.Events.Where(e => e.Kind.StartsWith("decode", StringComparison.Ordinal)), e => Assert.False(e.CodecPlaced));
        // The refused placement frees what it uploaded, and each round's end frees the codecs by name.
        Assert.True(device.Events.Count(e => e.Kind == "free codecs") >= 2 * (DuoReleaseFixture.Blocks + 1));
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
        Device device = new(_cpu, _codecWeight) { Capacity = 1L << 20 };

        ArgumentException error = Assert.Throws<ArgumentException>(() => new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = device.Backend, VideoPlan = plan },
            (_, _) => DuoReleaseFixture.Codecs() with { Weights = () => [_codecWeight] }));

        Assert.Contains("needs about", error.Message, StringComparison.Ordinal);
        Assert.Empty(device.Events);
    }

    /// <summary>The released model (50 blocks of 56 heads of 128, F32 history), one 17-frame block with a 34-frame window, on the 4090 reading.
    /// The decode needs the history, the codec weights and the decode's scratch, and the reading had 13.45 GB beside the codecs: the four sizes
    /// that need fit, 1024x1280 is refused. The history rows are <c>reference + 64 shared + one block</c>, as a run folder made by
    /// <c>make_duo_run.py</c> gives them.</summary>
    [Theory]
    [InlineData(320, 384, 842, true)]
    [InlineData(448, 640, 1802, true)]
    [InlineData(640, 832, 3242, true)]
    [InlineData(640, 1024, 3962, true)]
    [InlineData(1024, 1280, 7802, false)]
    public async Task TheReleasedModelPlansOnThe4090Reading(int width, int height, int rows, bool fits)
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

        DuoMemoryPlan plan = DuoMemoryPlan.For(input, config, VideoDecoderBytes, DuoRecipe.DecodeBytes(decoder, width, height), backend: null);
        DeviceMemoryUsage reading = new(FreeWithCodecs + VideoDecoderBytes, 25_252_000_000L, -1, -1, -1, -1);
        _output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{width}x{height}: rows {input.CacheRows}, {plan.Describe()}, denoise scratch {plan.ForwardBytes / 1e9:F2} GB, decode margin "
            + $"{(reading.FreeBytes - plan.DecodePeakBytes) / 1e9:F2} GB"));

        Assert.Equal(rows, input.CacheRows);
        Assert.Equal(rows * 50L * 2 * 56 * 128 * sizeof(float), plan.HistoryBytes);
        if (fits)
        {
            plan.RequireFits(reading, width, height);
        }
        else
        {
            ArgumentException error = Assert.Throws<ArgumentException>(() => plan.RequireFits(reading, width, height));
            Assert.Contains($"Duo at {width}x{height} needs about", error.Message, StringComparison.Ordinal);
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

    private DuoRecipePipeline Build(Device device) => new DuoRecipe().Build(
        new RecipeContext { CheckpointPath = _release.Release, Backend = device.Backend },
        (_, _) => DuoReleaseFixture.Codecs() with
        {
            Video = backend => new DuoVideoStreamDecoder(backend, window =>
            {
                device.Log("decode video");
                return DuoReleaseFixture.Video(window);
            }),
            Audio = backend => new DuoAudioStreamDecoder(backend, window =>
                {
                    device.Log("decode audio");
                    return DuoReleaseFixture.Audio(window);
                }, AudioWidth, DuoCodecSpec.AudioHop, DuoCodecSpec.Get("duo_5_17").AudioLatents, lookaheadSteps: 0, contextSteps: 0),
            Weights = () => [_codecWeight],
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

    private sealed record Event(string Kind, bool CodecPlaced, long PoolBytes);

    private sealed class Immediate(Action<StepPreview> report) : IProgress<StepPreview>
    {
        public void Report(StepPreview value) => report(value);
    }

    /// <summary>Weights count against the capacity while placed; a freed weight's bytes go to the pool, which counts as used until it is trimmed (as
    /// <c>cuMemGetInfo</c> counts a stream-ordered pool's reserve). The compute is the CPU backend's.</summary>
    private sealed class Device
    {
        private readonly Dictionary<Tensor, long> _placed = new(ReferenceEqualityComparer.Instance);
        private readonly Tensor _codec;

        public Device(CpuBackend inner, Tensor codec)
        {
            _codec = codec;
            IBackend books = DispatchProxy.Create<IBackend, Proxy>();
            ((Proxy)(object)books).Device = this;
            Backend = ForwardingBackend.Create(inner, intercept: books, intercepted: Proxy.Members);
        }

        public IBackend Backend { get; }

        public long Capacity { get; init; } = 1L << 40;

        /// <summary>What the DiT fit test (<see cref="IBackend.GetVramInfo"/>) reads; null reads the books.</summary>
        public long? FitTestFree { get; init; }

        /// <summary>A placement that includes the codec weights runs out of memory.</summary>
        public bool RefuseCodecs { get; init; }

        public long ResidentBytes { get; private set; }

        public long PoolBytes { get; private set; }

        public long FreeBytes => Capacity - ResidentBytes - PoolBytes;

        public List<Event> Events { get; } = [];

        public void Log(string kind) => Events.Add(new Event(kind, _placed.ContainsKey(_codec), PoolBytes));

        public void Place(IEnumerable<Tensor> weights)
        {
            Tensor[] all = [.. weights];
            Log(all.Contains(_codec) ? "place codecs" : "place");
            if (RefuseCodecs && all.Contains(_codec))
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
            Log(all.Contains(_codec) ? "free codecs" : all.Length > 1 ? "free dit" : "free");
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
