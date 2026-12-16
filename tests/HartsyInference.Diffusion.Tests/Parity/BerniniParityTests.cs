using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Bernini-R's in-context path against ByteDance's own transformer and sampler, on random two-layer experts: one forward
/// with every stream joined, the guidance fold, the sigma grid, and the whole denoise loop of every guidance mode from the
/// reference's noise. The fixture is written by <c>tests/python-reference/dump_bernini.py tiny</c> (versions in <c>meta.json</c>).
/// F32 CPU on both sides.</summary>
public sealed class BerniniParityTests(ITestOutputHelper output)
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "bernini_tiny");
    private static readonly JsonElement Meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json"))).RootElement;

    // Relative RMS. The forward runs at timestep 1, where the sinusoid has no rounding to speak of.
    private const double ForwardTolerance = 5e-6;

    private const double TrajectoryTolerance = 1e-5;

    private static WanVideoConfig Tiny => new()
    {
        NumHeads = 2, HeadDim = 24, NumLayers = 2, FfnDim = 32, InChannels = 4, OutChannels = 4, VaeLatentChannels = 4,
        TextDim = 16, FreqDim = 16, VaeSpatialCompression = 8,
    };

    [Fact]
    public void AForwardWithEveryStreamJoinedMatchesTheReference()
    {
        using Fixture fixture = new();
        using Tensor expected = fixture.Get("velocity");

        using Tensor velocity = fixture.High.ForwardInContext(fixture.Backend, fixture.Noise, fixture.Prompt, 1f,
            [new WanContextLatent(fixture.Video, 1f), new WanContextLatent(fixture.Images[0], 2.5f)]);

        AssertClose("velocity", expected, velocity, ForwardTolerance);
    }

    [Fact]
    public void AnEmptyContextIsThePlainForward()
    {
        using Fixture fixture = new();

        using Tensor plain = fixture.High.Forward(fixture.Backend, fixture.Noise, fixture.Prompt, 600f);
        using Tensor empty = fixture.High.ForwardInContext(fixture.Backend, fixture.Noise, fixture.Prompt, 600f, []);

        Assert.True(plain.AsReadOnlySpan<float>().SequenceEqual(empty.AsReadOnlySpan<float>()));
    }

    /// <summary>The rotary tables are cached by layout. A source id, a stream's shape and the stream order each change them.</summary>
    [Fact]
    public void ALayoutNeverReadsAnotherLayoutsRotaryTable()
    {
        using Fixture shared = new();
        WanContextLatent[][] layouts =
        [
            [new(shared.Images[0], 1f)], [new(shared.Images[0], 2f)], [new(shared.Images[1], 1f)],
            [new(shared.Images[0], 1f), new(shared.Images[1], 2f)], [new(shared.Images[1], 1f), new(shared.Images[0], 2f)], [],
        ];
        foreach (WanContextLatent[] layout in layouts.Concat(layouts))
        {
            using Fixture fresh = new();
            using Tensor expected = fresh.High.ForwardInContext(fresh.Backend, fresh.Noise, fresh.Prompt, 600f, layout);
            using Tensor actual = shared.High.ForwardInContext(shared.Backend, shared.Noise, shared.Prompt, 600f, layout);
            Assert.True(expected.AsReadOnlySpan<float>().SequenceEqual(actual.AsReadOnlySpan<float>()));
        }
    }

    [Fact]
    public void AProjectedFoldWithALowNormLimitMatchesTheReference()
    {
        using Fixture fixture = new();
        using Tensor expected = fixture.Get("chain_guided");
        // The fold writes into the first prediction, and a loader's tensors are read-only views of the file.
        using Tensor mapped = fixture.Get("chain_0"), first = mapped.To(mapped.Device), second = fixture.Get("chain_1"), third = fixture.Get("chain_2");

        ChainedGuidance.CombineProjectedInPlace(fixture.Noise, Meta.GetProperty("chain_sigma").GetSingle(), [first, second, third],
            [4.5f, 4f], eta: 0.5f, normThreshold: 3f);

        AssertClose("guided", expected, first, 1e-6);
    }

    [Fact]
    public void TheSigmaGridIsDiffusers()
    {
        FlowUniPCMultistepScheduler scheduler = new();
        scheduler.SetDiffusersTimesteps(40, 5f);

        Assert.Equal(Meta.GetProperty("timesteps_40").EnumerateArray().Select(t => t.GetSingle()), scheduler.Timesteps.ToArray());
        float[] expected = [.. Meta.GetProperty("sigmas_40").EnumerateArray().Select(s => s.GetSingle())];
        Assert.Equal(expected.Length, scheduler.Sigmas.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], scheduler.Sigmas[i], 1e-7f);
    }

    [Theory]
    [InlineData("t2v_apg", BerniniTask.TextToVideo, 0, 0, false)]
    [InlineData("v2v_apg", BerniniTask.VideoEdit, 1, 0, false)]
    [InlineData("r2v_apg", BerniniTask.ReferenceToVideo, 0, 2, false)]
    [InlineData("r2v_apg_six", BerniniTask.ReferenceToVideo, 0, 6, false)]
    [InlineData("rv2v", BerniniTask.VideoEditWithReferences, 1, 2, false)]
    [InlineData("v2v", BerniniTask.ImageEdit, 0, 1, false)]
    [InlineData("rv2v_pair", BerniniTask.VideoEditWithReferences, 1, 1, true)]
    [InlineData("r2v_apg_pair", BerniniTask.ReferenceToVideo, 0, 2, true)]
    internal void TheDenoiseLoopMatchesTheReferencesSampler(string name, BerniniTask task, int videos, int images, bool pair)
    {
        using Fixture fixture = new();
        using Tensor expected = fixture.Get($"latent_{name}");
        using Tensor latent = Denoise(fixture, fixture.Backend, task, videos, images, pair);
        AssertClose(name, expected, latent, TrajectoryTolerance);
    }

    /// <summary>Streaming decides where a block's weights are, not what it computes, so the streamed pair must give the resident
    /// pair's bits across the switch of experts.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void AStreamedPairGivesTheResidentPairsBits()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Fixture fixture = new();
        using Tensor expected = fixture.Get("latent_rv2v_pair");

        using Tensor resident = Denoise(fixture, backend, BerniniTask.VideoEditWithReferences, 1, 1, pair: true, LowVramMode.ForceOff);
        using Tensor streamed = Denoise(fixture, backend, BerniniTask.VideoEditWithReferences, 1, 1, pair: true, LowVramMode.ForceOn);

        // CUDA attention scores in F16 and the linear layers read BF16 weights, so this only bounds gross errors.
        AssertClose("rv2v_pair on CUDA", expected, resident, 5e-2);
        Assert.True(resident.AsReadOnlySpan<float>().SequenceEqual(streamed.AsReadOnlySpan<float>()));
    }

    /// <summary>A run stopped while either expert is loaded leaves neither expert's weights on the device.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void AStoppedPairReleasesItsWeights(int stopAfterStep)
    {
        using Fixture fixture = new();
        IBackend proxy = BlockStreamingReleaseTests.RecordingBackend.Create(fixture.Backend, null!, out BlockStreamingReleaseTests.RecordingBackend recorder);
        IBackend backend = ForwardingBackend.Create(fixture.Backend, intercept: proxy,
            intercepted: new HashSet<string> { nameof(IBackend.PreloadWeights), nameof(IBackend.FreeWeights) });

        // Kept open past the check: the engine caches a pipeline after a stopped request, and disposing it frees the weights anyway.
        using WanVideoPipeline pipeline = OpenPipeline(fixture, backend, pair: true);

        Assert.Throws<OperationCanceledException>(() => Denoise(fixture, pipeline, BerniniTask.VideoEdit, 1, 0, progress =>
        {
            if (progress.Step == stopAfterStep) throw new OperationCanceledException();
        }));

        HashSet<Tensor> loaded = new(ReferenceEqualityComparer.Instance);
        foreach ((string kind, List<Tensor> tensors) in recorder.Calls)
        {
            if (kind == nameof(IBackend.PreloadWeights)) loaded.UnionWith(tensors);
            else loaded.ExceptWith(tensors);
        }
        Assert.Contains(recorder.Calls, call => call.Kind == nameof(IBackend.PreloadWeights));
        Assert.Empty(loaded);
    }

    /// <summary>An expert whose load fails part way (out of memory, say) must not stay on the device: nothing else knows it is there.</summary>
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(true, 2)]
    public void AnExpertThatFailsToLoadIsReleased(bool pair, int failingLoad)
    {
        using Fixture fixture = new();
        IBackend proxy = DispatchProxy.Create<IBackend, FailingLoads>();
        FailingLoads loads = (FailingLoads)(object)proxy;
        loads.FailAt = failingLoad;
        IBackend backend = ForwardingBackend.Create(fixture.Backend, intercept: proxy,
            intercepted: new HashSet<string> { nameof(IBackend.PreloadWeights), nameof(IBackend.FreeWeights) });
        using WanVideoPipeline pipeline = OpenPipeline(fixture, backend, pair);

        Assert.Throws<OutOfMemoryException>(() => Denoise(fixture, pipeline, BerniniTask.VideoEdit, 1, 0));

        Assert.Equal(failingLoad, loads.Loads);
        Assert.True(loads.UploadedByTheFailure > 0);
        Assert.Empty(loads.Resident);
    }

    /// <summary>A plain Wan 2.2 swap whose preload of the low-noise expert fails must not count the freed high-noise expert as loaded: the next
    /// swap back to it has to preload it again, and nothing of the failed load may stay on the card.</summary>
    [Fact]
    public void AFailedSwapDoesNotCountTheFreedExpertAsLoaded()
    {
        using Fixture fixture = new();
        IBackend proxy = DispatchProxy.Create<IBackend, FailingLoads>();
        FailingLoads loads = (FailingLoads)(object)proxy;
        loads.FailAt = 2;
        IBackend backend = ForwardingBackend.Create(fixture.Backend, intercept: proxy,
            intercepted: new HashSet<string> { nameof(IBackend.PreloadWeights), nameof(IBackend.FreeWeights) });
        using WanVideoPipeline pipeline = OpenPipeline(fixture, backend, pair: true);
        MethodInfo swap = typeof(WanVideoPipeline).GetMethod("SwapToExpert", BindingFlags.NonPublic | BindingFlags.Instance)!;

        swap.Invoke(pipeline, [fixture.High]);
        TargetInvocationException failed = Assert.Throws<TargetInvocationException>(() => swap.Invoke(pipeline, [fixture.Low]));
        Assert.IsType<OutOfMemoryException>(failed.InnerException);
        Assert.Empty(loads.Resident);

        swap.Invoke(pipeline, [fixture.High]);
        Assert.Equal(3, loads.Loads);
        Assert.NotEmpty(loads.Resident);
    }

    /// <summary>Uploads half of the load it is told to fail, then throws.</summary>
    public class FailingLoads : DispatchProxy
    {
        public int FailAt { get; set; }

        public int Loads { get; private set; }

        public int UploadedByTheFailure { get; private set; }

        public HashSet<Tensor> Resident { get; } = new(ReferenceEqualityComparer.Instance);

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            List<Tensor> weights = [.. (IEnumerable<Tensor>)args![0]!];
            if (method!.Name == nameof(IBackend.FreeWeights))
            {
                Resident.ExceptWith(weights);
                return null;
            }
            if (++Loads != FailAt)
            {
                Resident.UnionWith(weights);
                return null;
            }
            UploadedByTheFailure = weights.Count / 2;
            Resident.UnionWith(weights.Take(UploadedByTheFailure));
            throw new OutOfMemoryException("The test's card is full.");
        }
    }

    /// <summary>The loop takes the noise over, so a request it refuses before the first step must release it too.</summary>
    [Fact]
    public void ARefusedRequestReleasesTheNoise()
    {
        using Fixture fixture = new();
        using WanVideoPipeline pipeline = OpenPipeline(fixture, fixture.Backend, pair: false);
        WanInContextGuidance guidance = BerniniRequestRules.BuildGuidance(BerniniTask.TextToVideo, [], [], textScale: 4f);
        Tensor noise = fixture.Noise.To(fixture.Noise.Device);

        Assert.ThrowsAny<ArgumentException>(() => pipeline.DenoiseInContext(fixture.Prompt, fixture.Negative, noise,
            new VideoGenerationRequest { Prompt = "", CfgScale = 4f, Width = 48, Height = 32, Steps = 0 }, guidance));

        Assert.Throws<ObjectDisposedException>(() => noise.AsSpan<float>().Length);
    }

    private static WanVideoPipeline OpenPipeline(Fixture fixture, IBackend backend, bool pair, LowVramMode? streaming = null) =>
        new(backend, fixture.High, vae: null!, pair ? Tiny with { BoundaryRatio = 0.875f } : Tiny, transformer2: pair ? fixture.Low : null)
        {
            InContextStreamingMode = streaming,
        };

    private static Tensor Denoise(Fixture fixture, IBackend backend, BerniniTask task, int videos, int images, bool pair,
        LowVramMode? streaming = null)
    {
        using WanVideoPipeline pipeline = OpenPipeline(fixture, backend, pair, streaming);
        return Denoise(fixture, pipeline, task, videos, images);
    }

    private static Tensor Denoise(Fixture fixture, WanVideoPipeline pipeline, BerniniTask task, int videos, int images,
        Action<GenerationProgress>? onProgress = null)
    {
        WanInContextGuidance guidance = BerniniRequestRules.BuildGuidance(task, Enumerable.Repeat(fixture.Video, videos).ToList(),
            fixture.Images.Take(images).ToList(), textScale: 4f);
        return pipeline.DenoiseInContext(fixture.Prompt, fixture.Negative, fixture.Noise.To(fixture.Noise.Device), new VideoGenerationRequest
        {
            Prompt = "", CfgScale = 4f, Width = 48, Height = 32, Steps = Meta.GetProperty("steps").GetInt32(),
            FlowShift = Meta.GetProperty("shift").GetSingle(),
        }, guidance, onProgress);
    }

    private void AssertClose(string what, Tensor expected, Tensor actual, double tolerance)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        double error = 0, power = 0;
        for (int i = 0; i < e.Length; i++)
        {
            error += ((double)a[i] - e[i]) * ((double)a[i] - e[i]);
            power += (double)e[i] * e[i];
        }
        double relative = Math.Sqrt(error / power);
        output.WriteLine($"{what}: relative RMS {relative:E2} (limit {tolerance:E0})");
        Assert.True(relative <= tolerance, $"{what}: relative RMS {relative:E3} exceeds {tolerance:E0}.");
    }

    private sealed class Fixture : IDisposable
    {
        private readonly SafeTensorsLoader _high = Load("high"), _low = Load("low"), _reference = Load("reference");

        public Fixture()
        {
            High = Expert(_high);
            Low = Expert(_low);
            (Noise, Video) = (Get("noise"), Get("video"));
            Images = [.. Enumerable.Range(0, 6).Select(i => Get($"image_{i}"))];
            (Prompt, Negative) = (Rows("prompt"), Rows("negative"));
        }

        public CpuBackend Backend { get; } = new();

        public WanVideoTransformer High { get; }

        public WanVideoTransformer Low { get; }

        public Tensor Noise { get; }

        public Tensor Video { get; }

        public Tensor[] Images { get; }

        public Tensor Prompt { get; }

        public Tensor Negative { get; }

        public Tensor Get(string name) => _reference.GetTensor(name);

        public void Dispose()
        {
            foreach (IDisposable item in new IDisposable[] { High, Low, Noise, Video, Prompt, Negative, _high, _low, _reference, Backend }) item.Dispose();
            foreach (Tensor image in Images) image.Dispose();
        }

        private static SafeTensorsLoader Load(string name)
        {
            SafeTensorsLoader loader = new();
            loader.Load(Path.Combine(Dir, $"{name}.safetensors"));
            return loader;
        }

        private static WanVideoTransformer Expert(SafeTensorsLoader weights)
        {
            WanVideoTransformer transformer = new(Tiny);
            transformer.LoadWeights(weights.GetAllTensors());
            return transformer;
        }

        // The engine takes the text features without a batch dimension.
        private Tensor Rows(string name)
        {
            using Tensor batched = Get(name);
            Tensor rows = new(new TensorShape(batched.Shape[1], batched.Shape[2]), DType.F32);
            batched.AsReadOnlySpan<float>().CopyTo(rows.AsSpan<float>());
            return rows;
        }
    }
}
