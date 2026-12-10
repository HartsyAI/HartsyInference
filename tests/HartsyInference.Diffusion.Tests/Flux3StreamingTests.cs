using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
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
    private const int Steps = 2, Depth = 2, Joint = 3, Side = 32;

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

    /// <summary>An edit on the card gives the CPU's image. The reference tokens once came back as zeros, dropped by the activation sweep after the
    /// VAE phase; the comparison above cannot see that, because both of its runs lost them.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void OnCuda_AnEdit_GivesTheCpuImage()
    {
        foreach (bool flowMap in new[] { false, true })
        {
            byte[] expected, unconditioned;
            using (Fixture cpu = new(flowMap))
            {
                expected = cpu.Generate(LowVramMode.ForceOff, reference: true);
                unconditioned = cpu.Generate(LowVramMode.ForceOff, reference: true, blankReference: true);
            }
            using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            using Fixture fixture = new(flowMap, cuda);
            byte[] actual = fixture.Generate(LowVramMode.ForceOff, reference: true);
            double distance = MeanDifference(actual, expected), effect = MeanDifference(unconditioned, expected);
            Assert.True(effect > 1, $"flow map {flowMap}: the reference moves the CPU's image by only {effect:F3} levels, so this test shows nothing");
            Assert.True(distance < 0.1 * effect, $"flow map {flowMap}: CUDA is {distance:F3} levels from the CPU; the reference is worth {effect:F3}");
        }
    }

    private static double MeanDifference(byte[] a, byte[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, static (x, y) => Math.Abs(x - y)).Average();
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

    private sealed class Fixture : IDisposable
    {
        /// <summary>Two taps of the 32-wide tiny encoder.</summary>
        public const int Context = 64;

        private const int Hidden = 128, Mlp = 384, EncoderHidden = 32, EncoderLayers = 2, Vocabulary = 64;

        private readonly IDisposable _knobs = KnobProfile.Create("flux3-streaming").With(EngineKnobs.DitF16, false).With(EngineKnobs.KeepModels, true).Push();
        private readonly Random _rng = new(5);
        private readonly LlamaStyleEncoder _encoder;
        private readonly Tensor _bnMean = IrisZTestData.Filled(0f, IrisZTestData.Channels);
        private readonly Tensor _bnVar = IrisZTestData.Filled(1f, IrisZTestData.Channels);

        /// <param name="flowMap">True for the step-distilled build.</param>
        /// <param name="device">Runs and places everything on this backend; null runs on the CPU and places on the counting stand-in.</param>
        public Fixture(bool flowMap, IBackend? device = null)
        {
            Dictionary<string, Tensor> weights = TransformerWeights(flowMap);
            Flux3Config config = Flux3Config.FromWeights(weights) with
            {
                InChannels = IrisZTestData.Channels, VaeLatentChannels = IrisZTestData.LatentChannels, ContextInDim = Context, TextEncoderLayers = [1, 2],
            };
            Transformer = new Flux3Transformer(config);
            Transformer.LoadWeights(weights);
            _encoder = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_VL_4B with
            {
                HiddenSize = EncoderHidden, NumLayers = EncoderLayers, NumQueryHeads = 2, NumKvHeads = 1, HeadDim = 16, IntermediateSize = 64, VocabSize = Vocabulary,
            });
            _encoder.LoadWeights(EncoderWeights());
            IrisZTestData.VaeWeights vaeWeights = new();
            VaeDecoder decoder = new(IrisZTestData.Vae);
            decoder.LoadWeights(vaeWeights);
            VaeEncoder encoder = new(IrisZTestData.Vae);
            encoder.LoadWeights(vaeWeights);
            IBackend placement = Flux2EditStreamingFixture.StreamingCpuBackend.Create(Cpu, Cache, out Flux2EditStreamingFixture.StreamingCpuBackend backend);
            Backend = backend;
            Pipeline = new Flux3Pipeline(device ?? Cpu, _encoder, Transformer, decoder, encoder, _bnMean, _bnVar)
            {
                PlacementBackendOverride = device is null ? placement : null,
            };
        }

        public CpuBackend Cpu { get; } = new();

        public Flux3Transformer Transformer { get; }

        public Flux3Pipeline Pipeline { get; }

        public Flux2EditStreamingFixture.StreamingCpuBackend Backend { get; }

        public Flux2EditStreamingFixture.CountingCache Cache { get; } = new();

        /// <param name="blankReference">Sends a mid-grey reference, near the zeros a lost one becomes.</param>
        public byte[] Generate(LowVramMode mode, bool reference, Action<GenerationProgress>? onStep = null, bool blankReference = false)
        {
            Pipeline.StreamingMode = mode;
            using Tensor image = IrisZTestData.Random(new Random(3), 1, 3, Side, Side);
            if (blankReference)
                image.AsSpan<float>().Clear();
            TextToImageRequest request = new() { Prompt = "", Width = Side, Height = Side, Steps = Steps, CfgScale = 3.5f, Seed = 1 };
            return Pipeline.Generate(Prompt(7, 8, 9), Prompt(4), request, reference ? [image] : null, onStep).rgbData;
        }

        private static Flux3PromptTokens Prompt(params int[] ids)
        {
            float[] ones = new float[ids.Length];
            Array.Fill(ones, 1f);
            return new Flux3PromptTokens(new WeightedTokenSequence(ids, ones) { UniformWeight = 1f }.PadToMultiple(8, 0), ids.Length);
        }

        private Dictionary<string, Tensor> TransformerWeights(bool flowMap)
        {
            Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
            {
                ["emb_in.image.weight"] = Random(Hidden, IrisZTestData.Channels),
                ["emb_in.image_cond.weight"] = Random(Hidden, IrisZTestData.Channels),
                ["txt_in.weight"] = Random(Hidden, Context),
                ["time_in.in_layer.weight"] = Random(Hidden, 256),
                ["time_in.out_layer.weight"] = Random(Hidden, Hidden),
                ["final_layer.image.adaLN_modulation.1.weight"] = Random(2 * Hidden, Hidden),
                ["final_layer.image.linear.weight"] = Random(IrisZTestData.Channels, Hidden),
            };
            if (flowMap)
            {
                w["ref_time_in.in_layer.weight"] = Random(Hidden, 256);
                w["ref_time_in.out_layer.weight"] = Random(Hidden, Hidden);
            }
            foreach (string mode in new[] { "image", "image_cond", "txt" })
            {
                w[$"early_stream_modulations.{mode}.lin.weight"] = Random(3 * Hidden, Hidden);
                w[$"single_stream_modulations.{mode}.lin.weight"] = Random(3 * Hidden, Hidden);
            }
            foreach ((string stack, int count) in new[] { ("content_mode_blocks.image", Depth), ("content_mode_blocks.image_cond", Depth), ("txt_mode_blocks", Depth), ("single_blocks", Joint) })
            {
                for (int i = 0; i < count; i++)
                {
                    foreach (string projection in new[] { "q_proj", "k_proj", "v_proj", "attn_out" })
                        w[$"{stack}.{i}.{projection}.weight"] = Random(Hidden, Hidden);
                    w[$"{stack}.{i}.mlp_in.weight"] = Random(2 * Mlp, Hidden);
                    w[$"{stack}.{i}.mlp_out.weight"] = Random(Hidden, Mlp);
                    w[$"{stack}.{i}.norm.query_norm.weight"] = IrisZTestData.Filled(1f, Hidden);
                    w[$"{stack}.{i}.norm.key_norm.weight"] = IrisZTestData.Filled(1f, Hidden);
                }
            }
            return w;
        }

        private Dictionary<string, Tensor> EncoderWeights()
        {
            Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
            {
                ["model.embed_tokens.weight"] = Random(Vocabulary, EncoderHidden),
                ["model.norm.weight"] = IrisZTestData.Filled(1f, EncoderHidden),
            };
            for (int i = 0; i < EncoderLayers; i++)
            {
                string layer = $"model.layers.{i}";
                w[$"{layer}.input_layernorm.weight"] = IrisZTestData.Filled(1f, EncoderHidden);
                w[$"{layer}.post_attention_layernorm.weight"] = IrisZTestData.Filled(1f, EncoderHidden);
                w[$"{layer}.self_attn.q_proj.weight"] = Random(EncoderHidden, EncoderHidden);
                w[$"{layer}.self_attn.k_proj.weight"] = Random(16, EncoderHidden);
                w[$"{layer}.self_attn.v_proj.weight"] = Random(16, EncoderHidden);
                w[$"{layer}.self_attn.o_proj.weight"] = Random(EncoderHidden, EncoderHidden);
                w[$"{layer}.self_attn.q_norm.weight"] = IrisZTestData.Filled(1f, 16);
                w[$"{layer}.self_attn.k_norm.weight"] = IrisZTestData.Filled(1f, 16);
                w[$"{layer}.mlp.gate_proj.weight"] = Random(64, EncoderHidden);
                w[$"{layer}.mlp.up_proj.weight"] = Random(64, EncoderHidden);
                w[$"{layer}.mlp.down_proj.weight"] = Random(EncoderHidden, 64);
            }
            return w;
        }

        private Tensor Random(params long[] shape) => IrisZTestData.Random(_rng, shape);

        public void Dispose()
        {
            Pipeline.Dispose();
            Transformer.Dispose();
            _encoder.Dispose();
            _bnMean.Dispose();
            _bnVar.Dispose();
            Cpu.Dispose();
            _knobs.Dispose();
        }
    }
}
