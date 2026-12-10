using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.LLM.Tests;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The FLUX.3 pipeline with its transformer placed by <see cref="DenoiserPlacement"/>, streamed and resident, on random tiny weights.
/// As in <see cref="Flux2EditStreamingTests"/>, the CPU backend runs the forward and a stand-in cache counts the uploads, so this checks which
/// blocks the pipeline places, in what order, and that nothing outlives the run; it cannot show that device copies compute the same.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class Flux3StreamingTests
{
    private const int Depth = Flux3TinyPipeline.Depth, Joint = Flux3TinyPipeline.Joint;

    [Theory]
    // The guided build runs its text and reference blocks once, before the loop, so only the image and joint blocks are placed.
    [InlineData(false, false, Depth + Joint)]
    [InlineData(false, true, Depth + Joint)]
    // The flow map runs them every step; without references their blocks are never uploaded.
    [InlineData(true, false, 2 * Depth + Joint)]
    [InlineData(true, true, 3 * Depth + Joint)]
    public void AStreamedRun_GivesTheResidentImage_AndReleasesEveryBlock(bool flowMap, bool reference, int blocks)
    {
        using Fixture fixture = new(flowMap);

        byte[] resident = fixture.Generate(LowVramMode.ForceOff, reference);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(0, fixture.Cache.Loads);

        // The first prompt encode already freed every weight, to make room for the encoder; only the second run's frees count.
        fixture.Backend.Freed.Clear();
        byte[] streamed = fixture.Generate(LowVramMode.ForceOn, reference);
        Assert.Equal(blocks, fixture.Transformer.BlockCount);
        Assert.Equal(blocks, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(resident, streamed);

        Assert.True(fixture.Cache.Loads > 0);
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }

    /// <summary>The guided build's text and reference blocks run once, so they leave the device before the first step; the others stay for the loop.</summary>
    [Fact]
    public void TheGuidedBuild_FreesItsConditioningBlocksBeforeTheLoop()
    {
        using CpuBackend cpu = new();
        IBackend frees = Flux2EditStreamingFixture.StreamingCpuBackend.Create(cpu, new Flux2EditStreamingFixture.CountingCache(),
            out Flux2EditStreamingFixture.StreamingCpuBackend recorder);
        IBackend device = ForwardingBackend.Create(cpu, intercept: frees, intercepted: new HashSet<string> { nameof(IBackend.FreeWeights), nameof(IBackend.FreeMemoryBytes) });
        using Fixture fixture = new(flowMap: false, device);
        Tensor[] conditioning = [.. fixture.Transformer.EnumerateConditioningBlocks(withReferences: true)];
        HashSet<Tensor>? freedAtFirstStep = null;
        fixture.Generate(LowVramMode.ForceOff, reference: true);
        recorder.Freed.Clear();
        fixture.Generate(LowVramMode.ForceOff, reference: true, _ => freedAtFirstStep ??= [.. recorder.Freed]);
        Assert.NotNull(freedAtFirstStep);
        Assert.All(conditioning, weight => Assert.Contains(weight, freedAtFirstStep));
        Assert.All(fixture.Transformer.EnumerateWeights().Except(conditioning), weight => Assert.DoesNotContain(weight, freedAtFirstStep));
    }

    /// <summary>A transformer kept from the last run gives way when the next run's uploads do not fit beside it, and only then.</summary>
    [Fact]
    public void AKeptTransformer_IsFreedWhenMoreDoesNotFitBesideIt()
    {
        using Fixture fixture = new(flowMap: false);
        IBackend device = Flux2EditStreamingFixture.StreamingCpuBackend.Create(fixture.Cpu, new Flux2EditStreamingFixture.CountingCache(),
            out Flux2EditStreamingFixture.StreamingCpuBackend recorder);
        DenoiserPlacement placement = new(fixture.Cpu, fixture.Transformer, fixture.Transformer.EnumerateWeights, "test")
        {
            PlanningBackendOverride = device, Mode = LowVramMode.ForceOff,
        };
        placement.MakeRoom(long.MaxValue);
        Assert.Empty(recorder.Freed);
        placement.Close(placement.Open(0, 1), failed: false);
        Assert.Empty(recorder.Freed);

        recorder.FreeBytes = 1000;
        placement.MakeRoom(1000);
        Assert.Empty(recorder.Freed);
        placement.MakeRoom(1001);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, recorder.Freed));
        recorder.Freed.Clear();
        placement.MakeRoom(1001);
        Assert.Empty(recorder.Freed);
    }

    /// <summary>References sent to a distilled build placed without them would run blocks nobody uploaded.</summary>
    [Fact]
    public void ReferencesOutsideThePlannedPass_AreRefused()
    {
        using Fixture fixture = new(flowMap: true);
        fixture.Transformer.PlanPass(withReferences: false);
        fixture.Transformer.BeforeBlockForward = static _ => { };
        using Tensor text = IrisZTestData.Random(new Random(1), 1, 4, Fixture.Context);
        using Tensor tokens = IrisZTestData.Random(new Random(2), 1, 4, IrisZTestData.Channels);
        Assert.Throws<InvalidOperationException>(() =>
            fixture.Transformer.Forward(fixture.Cpu, tokens, 2, 2, 0.5f, new Flux3ConditionInput(text, tokens, [(2, 2)]), null, 0.2f));
        fixture.Transformer.BeforeBlockForward = null;
    }

    /// <summary>The same comparison with real device copies: the streamed blocks are uploaded, used and evicted on the card.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void OnCuda_AStreamedRun_GivesTheResidentImage()
    {
        foreach ((bool flowMap, bool reference) in new[] { (false, false), (false, true), (true, false), (true, true) })
        {
            using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            using Fixture fixture = new(flowMap, cuda);
            byte[] resident = fixture.Generate(LowVramMode.ForceOff, reference);
            Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
            byte[] streamed = fixture.Generate(LowVramMode.ForceOn, reference);
            Assert.Equal(fixture.Transformer.BlockCount, fixture.Pipeline.LastStreamedBlocks);
            Assert.Equal(resident, streamed);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BlocksRunInTheOrderTheyAreNumbered(bool flowMap)
    {
        using Fixture fixture = new(flowMap);
        fixture.Transformer.PlanPass(withReferences: flowMap);
        List<int> order = [];
        fixture.Transformer.BeforeBlockForward = order.Add;
        using Tensor text = IrisZTestData.Random(new Random(1), 1, 4, Fixture.Context);
        using Tensor tokens = IrisZTestData.Random(new Random(2), 1, 4, IrisZTestData.Channels);
        Flux3ConditionInput input = new(text, tokens, [(2, 2)]);
        using Flux3ConditionStates? states = flowMap ? null : fixture.Transformer.PrecomputeConditioning(fixture.Cpu, input);
        fixture.Transformer.Forward(fixture.Cpu, tokens, 2, 2, 0.5f, input, states, flowMap ? 0.2f : null).Dispose();
        Assert.Equal(Enumerable.Range(0, fixture.Transformer.BlockCount), order);
        Assert.Throws<InvalidOperationException>(() => fixture.Transformer.PlanPass(withReferences: false));
        fixture.Transformer.BeforeBlockForward = null;
    }

    /// <summary>A resident flow map kept for the next run was placed without its reference blocks, so an edit has to place it afresh.</summary>
    [Fact]
    public void AnEditAfterATextToImageRun_PlacesTheReferenceBlocksToo()
    {
        using Fixture fixture = new(flowMap: true);
        Tensor jointWeight = fixture.Transformer.GetBlock(fixture.Transformer.BlockCount - 1).EnumerateWeights().First();

        fixture.Generate(LowVramMode.Auto, reference: false);
        fixture.Backend.Freed.Clear();
        fixture.Generate(LowVramMode.Auto, reference: false);
        Assert.DoesNotContain(jointWeight, fixture.Backend.Freed);

        fixture.Generate(LowVramMode.Auto, reference: true);
        Assert.Contains(jointWeight, fixture.Backend.Freed);
        Assert.Equal(3 * Depth + Joint, fixture.Transformer.BlockCount);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
    }

    [Fact]
    public void ACancelledStreamedRun_ReleasesItsBlocksAndTheHook()
    {
        using Fixture fixture = new(flowMap: true);

        Assert.Throws<OperationCanceledException>(() =>
            fixture.Generate(LowVramMode.ForceOn, reference: false, _ => throw new OperationCanceledException()));

        Assert.True(fixture.Cache.Loads > 0);
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
    }

    /// <summary>A <see cref="Flux3TinyPipeline"/> whose placement is pinned per run, and planned on a counting stand-in when it runs on the CPU.</summary>
    private sealed class Fixture : IDisposable
    {
        public const int Context = Flux3TinyPipeline.Context;

        private readonly Flux3TinyPipeline _tiny;

        /// <param name="flowMap">True for the step-distilled build.</param>
        /// <param name="device">Runs and places everything on this backend; null runs on the CPU and places on the counting stand-in.</param>
        public Fixture(bool flowMap, IBackend? device = null)
        {
            _tiny = new Flux3TinyPipeline(flowMap, device);
            IBackend placement = Flux2EditStreamingFixture.StreamingCpuBackend.Create(Cpu, Cache, out Flux2EditStreamingFixture.StreamingCpuBackend backend);
            Backend = backend;
            Pipeline.PlacementBackendOverride = device is null ? placement : null;
        }

        public CpuBackend Cpu => _tiny.Cpu;

        public Flux3Transformer Transformer => _tiny.Transformer;

        public Flux3Pipeline Pipeline => _tiny.Pipeline;

        public Flux2EditStreamingFixture.StreamingCpuBackend Backend { get; }

        public Flux2EditStreamingFixture.CountingCache Cache { get; } = new();

        public byte[] Generate(LowVramMode mode, bool reference, Action<GenerationProgress>? onStep = null)
        {
            Pipeline.StreamingMode = mode;
            return _tiny.Generate(reference, onStep);
        }

        public void Dispose() => _tiny.Dispose();
    }
}
