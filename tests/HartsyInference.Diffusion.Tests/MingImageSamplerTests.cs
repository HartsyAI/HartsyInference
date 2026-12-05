using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Ming-Image sampler rules and the tiny denoise-and-decode path (CPU lane).
/// <para>Parity: the sigma, timestep and model-time arrays of <c>Fixtures/Ming/*_1024.npy</c> and <c>*_2048.npy</c> (from
/// <c>tools/ming-reference/make_tiny.py</c>, diffusers' step-count path with <c>mu</c>) are matched exactly. Both fixture
/// sizes sit on the 1.35 side of the 4096-token boundary. The below-4096 side has no reference array; it is held to the
/// upstream <c>calculate_shift</c> formula only, and that gap is stated in the PR.</para>
/// <para>The smoke runs the real tiny DiT and the 4-channel VAE fixture through
/// <see cref="MingImagePipeline.GenerateFromEmbeddings"/>. It checks shapes and finiteness, not pixels: the tiny weights have no
/// reference image.</para></summary>
public sealed class MingImageSamplerTests
{
    private static string Fixture(string name) => MingImageFixture.Path(name);

    [Theory]
    [InlineData(256, 0.5)]
    [InlineData(1024, 0.63)]
    [InlineData(4095, 1.1498307291666667)]
    [InlineData(4096, 1.35)]
    [InlineData(16384, 1.35)]
    public void SchedulerMu_FollowsUpstreamCalculateShift_OnBothSidesOfTheBoundary(int tokens, double expected)
    {
        Assert.Equal(expected, MingImagePipeline.SchedulerMu(tokens), precision: 12);
    }

    [Fact]
    public void SchedulerMu_AtOrAboveBoundary_EqualsUpstreamMaxShiftOfExactlyOnePointThreeFive()
    {
        // Upstream sets max_image_seq_len to the actual length above the boundary, so its linear map ends at max_shift.
        foreach (int tokens in new[] { 4096, 16384, 65536 })
        {
            double viaUpstreamMap = FlowMatchEulerDiscreteScheduler.DynamicShiftMu(tokens, maxSeqLen: tokens, maxShift: 1.35);
            Assert.Equal(1.35, viaUpstreamMap, precision: 12);
            Assert.Equal(1.35, MingImagePipeline.SchedulerMu(tokens));
        }
    }

    [Fact]
    public void SchedulerMu_IsComputedFromTheGenerationSize_NotTheRequestedOne()
    {
        // 1536x1024 is generated at 1248x832 (upstream's aspect table): 52 x 78 = 4056 tokens, below the boundary.
        int tokens = MingImagePipeline.ImageTokens(1248, 832);
        Assert.Equal(4056, tokens);
        Assert.Equal(FlowMatchEulerDiscreteScheduler.DynamicShiftMu(4056, maxShift: 1.15), MingImagePipeline.SchedulerMu(tokens), precision: 12);
        Assert.True(MingImagePipeline.SchedulerMu(tokens) < 1.35);
    }

    [Theory]
    [InlineData(1024, 1024, 4096)]
    [InlineData(2048, 2048, 16384)]
    [InlineData(512, 512, 1024)]
    [InlineData(96, 64, 24)]
    public void ImageTokens_IsTheLatentGridHalvedByThePatch(int width, int height, int expected)
    {
        Assert.Equal(expected, MingImagePipeline.ImageTokens(width, height));
    }

    [Theory]
    [InlineData(1000, 1024)]
    [InlineData(1024, 1000)]
    [InlineData(0, 1024)]
    public void ImageTokens_RejectsSidesThatAreNotMultiplesOf16(int width, int height)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => MingImagePipeline.ImageTokens(width, height));
    }

    [Theory]
    [InlineData(1024, "sigmas_1024", "timesteps_1024", "model_time_1024")]
    [InlineData(2048, "sigmas_2048", "timesteps_2048", "model_time_2048")]
    public void SigmaTimestepAndModelTimeArrays_MatchTheFixtures(int size, string sigmaName, string timestepName, string modelTimeName)
    {
        float[] expectedSigmas = ReadNpy(sigmaName + ".npy");
        float[] expectedTimesteps = ReadNpy(timestepName + ".npy");
        float[] expectedModelTime = ReadNpy(modelTimeName + ".npy");

        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(
            MingImagePipeline.SchedulerMu(MingImagePipeline.ImageTokens(size, size)), sigmaMin: 0.0);
        scheduler.SetTimesteps(12);

        // Exact: the fixtures are on the same grid, sigma_min = 0, and the engine's float64 path rounds to the same float32.
        Assert.Equal(expectedSigmas, scheduler.Sigmas());
        Assert.Equal(expectedTimesteps, scheduler.Timesteps.ToArray());
        float[] modelTime = scheduler.Timesteps.ToArray().Select(t => (1000f - t) / 1000f).ToArray();
        Assert.Equal(expectedModelTime, modelTime);

        // sigma_min = 0 (upstream pipeline.py:538): the last denoise sigma is exactly 0, and the terminal entry is 0.
        float[] sigmas = scheduler.Sigmas();
        Assert.Equal(0f, sigmas[11]);
        Assert.Equal(0f, sigmas[12]);
        Assert.Equal(0f, scheduler.Timesteps[11]);
    }

    [Theory]
    [InlineData(-0.001)]
    [InlineData(1.0)]
    [InlineData(double.NaN)]
    public void FromMuTrainingGrid_RejectsSigmaMinOutsideZeroToOne(double sigmaMin)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(1.35, sigmaMin, numTrainTimesteps: 1000));
    }

    [Fact]
    public void FromMuTrainingGrid_RejectsGridsWithFewerThanTwoTrainingSteps()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(1.35, 0.0, numTrainTimesteps: 1));
    }

    [Fact]
    public void DenoiseLatent_WithGuidanceOff_CallsTheModelOncePerStep_AndOnlyConditionally()
    {
        const int steps = 12;
        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(MingImagePipeline.SchedulerMu(4096), sigmaMin: 0.0);
        scheduler.SetTimesteps(steps);
        List<(int Step, bool Conditional)> calls = [];

        Tensor result = MingImagePipeline.DenoiseLatent(scheduler, Filled(1, 0.25f), cfgScale: 1.0f, (x, i, conditional) =>
        {
            calls.Add((i, conditional));
            return Filled(1, 0.0f);
        });
        result.Dispose();

        Assert.Equal(steps, calls.Count);
        Assert.All(calls, c => Assert.True(c.Conditional));
        Assert.Equal(Enumerable.Range(0, steps), calls.Select(c => c.Step));
    }

    [Fact]
    public void DenoiseLatent_WithGuidance_RunsTwoForwardsPerStep_AndGuidesAsPositivePlusScaleTimesDifference()
    {
        // Two steps: sigmas are 1, s1, 0. The velocity is cond + 3·(cond − uncond) = 2 + 3·(2 − 1) = 5, and the Euler step
        // negates it. So x_final = x0 − 5·(0 − 1) = x0 + 5, whatever s1 is.
        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(MingImagePipeline.SchedulerMu(4096), sigmaMin: 0.0);
        scheduler.SetTimesteps(2);
        int calls = 0;

        Tensor result = MingImagePipeline.DenoiseLatent(scheduler, Filled(1, 0.5f), cfgScale: 3.0f, (x, i, conditional) =>
        {
            calls++;
            return Filled(1, conditional ? 2.0f : 1.0f);
        });
        float value = result.AsSpan<float>()[0];
        result.Dispose();

        Assert.Equal(4, calls);
        Assert.Equal(5.5f, value, precision: 5);
    }

    [Fact]
    public void DenoiseLatent_GuidanceAtExactlyOne_IsGuidanceFree()
    {
        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(MingImagePipeline.SchedulerMu(4096), sigmaMin: 0.0);
        scheduler.SetTimesteps(3);
        int calls = 0;

        Tensor result = MingImagePipeline.DenoiseLatent(scheduler, Filled(1, 0.0f), cfgScale: 1.0f, (x, i, conditional) =>
        {
            calls++;
            return Filled(1, 0.0f);
        });
        result.Dispose();

        Assert.Equal(3, calls);
    }

    [Fact]
    public void DenoiseEmbeddings_TinyDit_ReturnsFiniteLatentOfTheDitGeometry_WithAndWithoutGuidance()
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader ditFile = new();
        ditFile.Load(Fixture("dit.safetensors"));
        using ZImageTransformer transformer = new(MingImageFixture.Config());
        transformer.LoadWeights(MingImageFixture.EngineWeights(ditFile));

        // The VAE is not used here: the fixture VAE is named in diffusers keys, which the engine decoder does not load.
        // Decode is covered by MingImageVaeDecodeTests on the real file, and by the 4090 run.
        using QwenImageVaeDecoder unloadedVae = new(VaeConfig.MingImage);
        MingImagePipeline pipeline = new(cpu, transformer, unloadedVae, MingImageFixture.Config());
        using Tensor connector = Reshape(MingImageFixture.Npy("dit_L20_cap_feats.npy"), 1, 256, 48);
        using Tensor directvlm = Reshape(MingImageFixture.Npy("dit_L20_cap_feats_2.npy"), 1, 20, 64);

        // 96x64 px is an 8x12 latent, the DiT's tiny geometry: 24 image tokens, below the 4096 boundary.
        using Tensor plain = pipeline.DenoiseEmbeddings(connector, directvlm, width: 96, height: 64, steps: 2, cfgScale: 1.0f, seed: 7);
        using Tensor guided = pipeline.DenoiseEmbeddings(connector, directvlm, width: 96, height: 64, steps: 2, cfgScale: 3.0f, seed: 7);

        AssertLatent(plain);
        AssertLatent(guided);
    }

    private static void AssertLatent(Tensor latent)
    {
        Assert.Equal(4, latent.Shape.Rank);
        Assert.Equal(1, latent.Shape[0]);
        Assert.Equal(16, latent.Shape[1]);
        Assert.Equal(8, latent.Shape[2]);
        Assert.Equal(12, latent.Shape[3]);
        Assert.All(latent.AsSpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void ToPixelBytes_MapsRgbAndAlphaFromTheirChannels_ThroughTheSharedUnitMapping()
    {
        // NCHW, two pixels. Each channel's values go through (x + 1) / 2 clamped to [0, 1], rounded to 8 bits.
        // Pixel 0: R -1 -> 0, G 0 -> 128, B -3 -> 0, A 2 -> 255. Pixel 1: R 1 -> 255, G 3 -> 255, B 0.5 -> 191, A -1 -> 0.
        using Tensor decoded = new(new TensorShape(1, 4, 1, 2), DType.F32);
        float[] values = [-1f, 1f, 0f, 3f, -3f, 0.5f, 2f, -1f];
        values.CopyTo(decoded.AsSpan<float>());

        (byte[] rgb, byte[] alpha) = MingImagePipeline.ToPixelBytes(decoded);

        Assert.Equal(new byte[] { 0, 128, 0, 255, 255, 191 }, rgb);
        Assert.Equal(new byte[] { 255, 0 }, alpha);
    }

    [Fact]
    public void ToRgbaBytes_InterleavesTheSameMappedChannelsAsToPixelBytes()
    {
        using Tensor decoded = new(new TensorShape(1, 4, 1, 2), DType.F32);
        float[] values = [-1f, 1f, 0f, 3f, -3f, 0.5f, 2f, -1f];
        values.CopyTo(decoded.AsSpan<float>());

        byte[] rgba = MingImagePipeline.ToRgbaBytes(decoded);

        Assert.Equal(new byte[] { 0, 128, 0, 255, 255, 255, 191, 0 }.Length, rgba.Length);
        Assert.Equal(new byte[] { 0, 128, 0, 255, 255, 255, 191, 0 }, rgba);
    }

    [Fact]
    public void DenoisePrompt_CutsTheDirectvlmStreamToThePromptsOwnRows_AsTheTwelveRowStreamWouldBe()
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader ditFile = new();
        ditFile.Load(Fixture("dit.safetensors"));
        using ZImageTransformer transformer = new(MingImageFixture.Config());
        transformer.LoadWeights(MingImageFixture.EngineWeights(ditFile));
        using QwenImageVaeDecoder unloadedVae = new(VaeConfig.MingImage);
        MingImagePipeline pipeline = new(cpu, transformer, unloadedVae, MingImageFixture.Config());

        // The directvlm stream is padded to 20 rows; the prompt owns 12. The cut must reach the DiT as exactly those 12 rows.
        using Tensor connector = Reshape(MingImageFixture.Npy("dit_L20_cap_feats.npy"), 1, 256, 48);
        using Tensor padded = Reshape(MingImageFixture.Npy("dit_L20_cap_feats_2.npy"), 1, 20, 64);
        using Tensor twelveRows = new(new TensorShape(1, 12, 64), DType.F32);
        padded.AsSpan<float>()[..(12 * 64)].CopyTo(twelveRows.AsSpan<float>());

        FakeEncoder encoder = new(connector, padded, directvlmLength: 12);
        using Tensor viaPrompt = pipeline.DenoisePrompt(encoder, "a prompt", width: 96, height: 64, steps: 2, cfgScale: 1.0f, seed: 7);
        using Tensor cut = pipeline.DenoiseEmbeddings(connector, twelveRows, width: 96, height: 64, steps: 2, cfgScale: 1.0f, seed: 7);
        using Tensor allRows = pipeline.DenoiseEmbeddings(connector, padded, width: 96, height: 64, steps: 2, cfgScale: 1.0f, seed: 7);

        AssertLatent(viaPrompt);
        Assert.True(viaPrompt.AsSpan<float>().SequenceEqual(cut.AsSpan<float>()), "The cut stream must match the 12-row stream exactly.");
        Assert.False(allRows.AsSpan<float>().SequenceEqual(cut.AsSpan<float>()), "The 20-row stream must differ: the padding rows are real keys.");
        Assert.Equal(1, encoder.Calls);
    }

    [Fact]
    public void DenoisePrompt_RefusesBatchesAndMismatchedLengths()
    {
        using IBackend cpu = new CpuBackend();
        using ZImageTransformer transformer = new(MingImageFixture.Config());
        using QwenImageVaeDecoder unloadedVae = new(VaeConfig.MingImage);
        MingImagePipeline pipeline = new(cpu, transformer, unloadedVae, MingImageFixture.Config());
        using Tensor connector = Reshape(MingImageFixture.Npy("dit_L20_cap_feats.npy"), 1, 256, 48);
        using Tensor directvlm = Reshape(MingImageFixture.Npy("dit_L20_cap_feats_2.npy"), 1, 20, 64);

        Assert.Throws<InvalidOperationException>(() => pipeline.DenoisePrompt(
            new FakeEncoder(connector, directvlm, directvlmLength: 21), "p", 96, 64, 2, 1.0f, 7));
        Assert.Throws<NotSupportedException>(() => pipeline.DenoisePrompt(
            new FakeEncoder(connector, directvlm, directvlmLength: 12, batch: 2), "p", 96, 64, 2, 1.0f, 7));
    }

    /// <summary>A conditioning encoder that returns fixed streams, to exercise the prompt path without the text encoder.</summary>
    private sealed class FakeEncoder(Tensor connector, Tensor directvlm, int directvlmLength, int batch = 1) : INamedConditioningEncoder
    {
        public int Calls { get; private set; }

        public IReadOnlyList<string> StreamNames { get; } = ["connector", "directvlm"];

        public NamedConditioning Encode(IBackend backend, IReadOnlyList<string> prompts)
        {
            Calls++;
            Dictionary<string, Tensor> streams = new() { ["connector"] = connector, ["directvlm"] = directvlm };
            Dictionary<string, IReadOnlyList<int>> lengths = new()
            {
                ["connector"] = Enumerable.Repeat(256, batch).ToArray(),
                ["directvlm"] = Enumerable.Repeat(directvlmLength, batch).ToArray(),
            };
            return new NamedConditioning(streams, lengths);
        }

        public IEnumerable<Tensor> EnumerateWeights() => [];
    }

    private static Tensor Filled(int count, float value)
    {
        Tensor t = new(new TensorShape(1, count), DType.F32);
        t.AsSpan<float>().Fill(value);
        return t;
    }

    private static Tensor Reshape(Tensor source, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        source.AsSpan<float>().CopyTo(t.AsSpan<float>());
        return t;
    }

    /// <summary>Reads a little-endian float32 <c>.npy</c> (v1 or v2 header) as a flat array.</summary>
    private static float[] ReadNpy(string name)
    {
        using Tensor t = MingImageFixture.Npy(name);
        return t.AsSpan<float>().ToArray();
    }
}
