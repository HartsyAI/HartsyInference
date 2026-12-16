using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Parity of the FLUX.2 reference-edit forward, the diffusers-layout reader and the pipeline loop against
/// diffusers (see <c>Fixtures/flux2_edit_tiny/meta.json</c> for the versions that wrote the fixture; regenerate with
/// <c>tests/python-reference/dump_flux2_edit_tiny.py</c>, whose <c>--stages</c> mode writes every intermediate in float32 and
/// float64 for a bisect). Random tiny weights in diffusers key names, F32 CPU on both sides.
/// This covers the DiT, the position ids, the shared timestep, CFG, the Euler step and the sigma schedule; the VAE and the
/// text encoder are separate and are covered by the real-weight layer-diff.</summary>
public sealed class Flux2EditParityTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "flux2_edit_tiny");

    // Relative RMS, measured on Windows x64 against the fixture; the bisect is in TROUBLESHOOTING.md (parity methodology).
    // From diffusers' own timestep sinusoid: 4.8e-7 (F32), 3.2e-7 (float64), 4.0e-7 (target only). diffusers F32 is itself
    // 3.7e-7 from float64, so this is the rounding floor; the bound is 3x the measurement.
    private const double ForwardTolerance = 1.5e-6;

    // Stock path, own sinusoid: velocity 7.9e-6 to 8.1e-6; the sinusoid is 5.4e-6 from diffusers' and 6.3e-6 from the exact
    // table (diffusers': 5.4e-6). One frequency rounds an ulp apart in torch's exp at a phase of 520 rad; another platform's
    // exp can round others, hence about 2.5x. A wrong T coordinate or timestep moves the output by 1e-2 or more.
    private const double StockForwardTolerance = 2e-5;
    private const double SinusoidTolerance = 1.5e-5;

    // Loop after steps 0, 1, 2: 6.5e-6, 1.7e-5, 1.1e-5, with sigmas and timesteps bit-equal to diffusers'. That is the
    // sinusoid alone under CFG 3.5: against a diffusers loop given a correctly rounded sinusoid it is 5.2e-7, 1.4e-6, 1.1e-6.
    private const double FirstStepTolerance = 2e-5;
    private const double LoopTolerance = 5e-5;

    private static Flux2Config Tiny => IrisZTestData.Config(modalities: 0);

    [Fact]
    public void TheDiffusersLayoutIsRecognisedAndSplitIntoTheCanonicalNames()
    {
        using SafeTensorsLoader weights = Weights();
        Dictionary<string, Tensor> raw = weights.GetAllTensors();
        Assert.True(Flux2CheckpointConverter.IsDiffusersLayout(raw.Keys));

        Dictionary<string, Tensor> converted = new Flux2CheckpointConverter(IrisZTestData.Hidden, IrisZTestData.Mlp).ConvertTransformer(raw);

        Assert.True(converted.ContainsKey("single_transformer_blocks.0.attn.linear_in_gate.weight"));
        Assert.True(converted.ContainsKey("single_transformer_blocks.1.attn.to_v.weight"));
        Assert.True(converted.ContainsKey("transformer_blocks.0.ff.linear_in_up.weight"));
        Assert.True(converted.ContainsKey("transformer_blocks.0.ff_context.linear_in_gate.weight"));
        Assert.False(converted.ContainsKey("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"));
        Assert.Equal(new TensorShape(IrisZTestData.Mlp, IrisZTestData.Hidden), converted["transformer_blocks.0.ff.linear_in_gate.weight"].Shape);
    }

    /// <summary>The load narrows every tensor into a copy. A copy that only fed a split is freed as soon as it is split, in both layouts: for a
    /// 9B those add up to 12 GB that would otherwise sit beside the converted weights until the garbage collector runs.</summary>
    [Theory]
    [InlineData("weights.safetensors")]
    [InlineData("weights_bfl.safetensors")]
    public void ACopyThatOnlyFedASplitIsFreedAndTheConvertedWeightsAreUnchanged(string file)
    {
        using SafeTensorsLoader weights = Load(file);
        Dictionary<string, Tensor> raw = weights.GetAllTensors();
        Flux2CheckpointConverter converter = new(IrisZTestData.Hidden, IrisZTestData.Mlp);
        Dictionary<string, Tensor> expected = converter.ConvertTransformer(raw);
        List<Tensor> copies = [];

        Dictionary<string, Tensor> converted = converter.ConvertTransformer(raw, stored =>
        {
            Tensor copy = Copy(stored);
            copies.Add(copy);
            return copy;
        });

        Assert.Equal(expected.Keys.Order(), converted.Keys.Order());
        foreach ((string key, Tensor weight) in converted)
            Assert.True(expected[key].AsReadOnlySpan<float>().SequenceEqual(weight.AsReadOnlySpan<float>()), key);
        HashSet<Tensor> kept = new(converted.Values, ReferenceEqualityComparer.Instance);
        Tensor[] dead = [.. copies.Where(copy => !kept.Contains(copy))];
        Assert.NotEmpty(dead);
        Assert.All(dead, copy => Assert.Throws<ObjectDisposedException>(() => copy.AsReadOnlySpan<float>().Length));
        foreach (Tensor weight in converted.Values) weight.Dispose();
    }

    /// <summary>A split that refuses its tensor (an MLP width the file does not have) frees the copy it was given and lets the error out.</summary>
    [Theory]
    [InlineData("weights.safetensors")]
    [InlineData("weights_bfl.safetensors")]
    public void ACopyWhoseConversionFailsIsFreed(string file)
    {
        using SafeTensorsLoader weights = Load(file);
        Dictionary<string, Tensor> raw = weights.GetAllTensors();
        string fused = raw.Keys.First(key => key is "transformer_blocks.0.ff.linear_in.weight" or "double_blocks.0.img_mlp.0.weight");
        // The fused weight comes first; the input projection after it only names the layout.
        string layout = Flux2CheckpointConverter.IsDiffusersLayout(raw.Keys) ? "x_embedder.weight" : "img_in.weight";
        Dictionary<string, Tensor> checkpoint = new() { [fused] = raw[fused], [layout] = raw[layout] };
        Flux2CheckpointConverter converter = new(IrisZTestData.Hidden, IrisZTestData.Mlp + 1);
        Tensor? copy = null;

        Assert.Throws<InvalidOperationException>(() => converter.ConvertTransformer(checkpoint, stored => copy = Copy(stored)));

        Assert.Throws<ObjectDisposedException>(() => copy!.AsReadOnlySpan<float>().Length);
        Assert.True(raw[fused].AsReadOnlySpan<float>().Length > 0, "the checkpoint's own tensor must stay readable");
    }

    [Fact]
    public void TheReferenceForwardMatchesDiffusers()
    {
        using IDisposable f32 = KnobProfile.Create("ovb-parity").With(EngineKnobs.DitF16, false).Push();
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = Weights();
        using Flux2Transformer transformer = Transformer(weights);
        using SafeTensorsLoader reference = Reference();
        using Tensor noise = reference.GetTensor("noise");
        using Tensor refTokens = reference.GetTensor("ref_tokens");
        using Tensor cond = reference.GetTensor("cond");
        using Tensor packed = Flux2LatentOps.Pack(backend, noise);
        Assert.Equal(6, packed.Shape[1]);

        using Tensor both = Concat(backend, packed, refTokens);
        using Tensor expected = reference.GetTensor("velocity_ref_sigma0p6");
        using Tensor expected64 = reference.GetTensor("velocity_ref_sigma0p6_f64");
        using Tensor aloneExpected = reference.GetTensor("velocity_noref_sigma0p6");

        // Everything after the timestep sinusoid, from the sinusoid diffusers used: the float32 floor.
        using SafeTensorsLoader sinusoids = Sinusoid();
        using Tensor sinusoid = sinusoids.GetTensor("sigma0p6");
        using (Tensor velocity = transformer.ForwardWithReferences(backend, both, cond, sinusoid, 2, 3, [0f, 10f]))
        {
            AssertRelRms("target + reference velocity vs float64, diffusers sinusoid", velocity, expected64, ForwardTolerance);
            AssertRelRms("target + reference velocity, diffusers sinusoid", velocity, expected, ForwardTolerance);
        }
        using (Tensor aloneVelocity = transformer.ForwardWithReferences(backend, packed, cond, sinusoid, 2, 3, [0f]))
            AssertRelRms("target-only velocity, diffusers sinusoid", aloneVelocity, aloneExpected, ForwardTolerance);

        // The stock path, which builds the sinusoid itself.
        using (Tensor velocity = transformer.ForwardWithReferences(backend, both, cond, 0.6f, 2, 3, [0f, 10f]))
        {
            AssertRelRms("target + reference velocity vs float64", velocity, expected64, StockForwardTolerance);
            AssertRelRms("target + reference velocity", velocity, expected, StockForwardTolerance);
        }
        using (Tensor aloneVelocity = transformer.ForwardWithReferences(backend, packed, cond, 0.6f, 2, 3, [0f]))
            AssertRelRms("target-only velocity", aloneVelocity, aloneExpected, StockForwardTolerance);
    }

    [Fact]
    public void TheTimestepSinusoidIsWithinExpRoundingOfDiffusersAndOfTheExactTable()
    {
        int channels = Tiny.TimestepChannels;
        using Tensor ours = new(new TensorShape(1, channels), DType.F32);
        DiTUtils.SinusoidalTimestepEmbedding(ours, 0.6f * 1000.0f, 1, channels);
        using SafeTensorsLoader sinusoids = Sinusoid();
        using Tensor diffusers = sinusoids.GetTensor("sigma0p6");
        AssertRelRms("timestep sinusoid", ours, diffusers, SinusoidTolerance);

        // The table in float64, [cos, sin]: both float32 tables sit a few 1e-6 from it, so neither is the reference for the other.
        using Tensor exact = new(new TensorShape(1, channels), DType.F32);
        Span<float> values = exact.AsSpan<float>();
        int half = channels / 2;
        for (int i = 0; i < half; i++)
        {
            double phase = 600.0 * Math.Exp(-Math.Log(10000.0) * i / half);
            values[i] = (float)Math.Cos(phase);
            values[half + i] = (float)Math.Sin(phase);
        }
        AssertRelRms("timestep sinusoid vs the float64 table", ours, exact, SinusoidTolerance);
        AssertRelRms("diffusers timestep sinusoid vs the float64 table", diffusers, exact, SinusoidTolerance);
    }

    [Fact]
    public void ThePipelineLoopMatchesDiffusersStepByStep()
    {
        using IDisposable f32 = KnobProfile.Create("ovb-parity").With(EngineKnobs.DitF16, false).Push();
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = Weights();
        using Flux2Transformer transformer = Transformer(weights);
        using SafeTensorsLoader reference = Reference();
        using Tensor noise = reference.GetTensor("noise");
        using Tensor refTokens = reference.GetTensor("ref_tokens");
        using Tensor cond = reference.GetTensor("cond");
        using Tensor uncond = reference.GetTensor("uncond");
        JsonElement meta = Meta();
        int steps = meta.GetProperty("steps").GetInt32();
        float guidance = (float)meta.GetProperty("guidance").GetDouble();

        using TinyEditPipeline tiny = new(backend, transformer);

        List<Tensor> latents = new();
        TextToImageRequest request = new()
        {
            Prompt = "",
            Width = 3 * 16,
            Height = 2 * 16,
            Steps = steps,
            CfgScale = guidance,
            Seed = 1,
            InitialNoise = noise,
        };
        // The preview is the packed latent un-packed and BatchNorm-denormalised; the same call turns the diffusers step into it.
        tiny.Pipeline.EditFromTokens(cond, uncond, [new ReferenceLatentTokens(refTokens, 2, 3)], request,
            progress => latents.Add(Copy(progress.Latent!)));
        try
        {
            Assert.Equal(steps, latents.Count);
            for (int i = 0; i < steps; i++)
            {
                using Tensor diffusersPacked = reference.GetTensor($"latents_step_{i}");
                using Tensor diffusers = tiny.Unpack(backend, diffusersPacked);
                AssertRelRms($"latents after step {i}", latents[i], diffusers, i == 0 ? FirstStepTolerance : LoopTolerance);
            }
        }
        finally
        {
            foreach (Tensor latent in latents) latent.Dispose();
        }
    }

    /// <summary>The two loops FLUX.2 Klein 9B runs without a photo, from BFL's single-file names as <c>flux-2-klein-9b.safetensors</c> ships them:
    /// the distilled build's 4 steps with one pass each, and the base build's true CFG.</summary>
    [Theory]
    [InlineData("distilled", 4, 1f)]
    [InlineData("base", 3, 4f)]
    public void TheTextToImageLoopMatchesDiffusersFromTheSingleFileLayout(string build, int steps, float guidance)
    {
        using IDisposable f32 = KnobProfile.Create("klein-parity").With(EngineKnobs.DitF16, false).Push();
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = Load("weights_bfl.safetensors");
        Assert.False(Flux2CheckpointConverter.IsDiffusersLayout(weights.GetAllTensors().Keys));
        using Flux2Transformer transformer = Transformer(weights);
        using SafeTensorsLoader inputs = Reference();
        using SafeTensorsLoader expected = Load("text_to_image.safetensors");
        using Tensor noise = inputs.GetTensor("noise");
        using Tensor cond = inputs.GetTensor("cond");
        using Tensor uncond = inputs.GetTensor("uncond");
        using TinyEditPipeline tiny = new(backend, transformer);
        TextToImageRequest request = new()
        {
            Prompt = "",
            Width = 3 * 16,
            Height = 2 * 16,
            Steps = steps,
            CfgScale = guidance,
            Seed = 1,
            InitialNoise = noise,
        };

        List<Tensor> latents = new();
        try
        {
            tiny.Pipeline.EditFromTokens(cond, guidance > 1f ? uncond : null, [], request, progress => latents.Add(Copy(progress.Latent!)));

            Assert.Equal(steps, latents.Count);
            for (int i = 0; i < steps; i++)
            {
                using Tensor diffusersPacked = expected.GetTensor($"{build}_step_{i}");
                using Tensor diffusers = tiny.Unpack(backend, diffusersPacked);
                AssertRelRms($"{build} latents after step {i}", latents[i], diffusers, LoopTolerance);
            }
        }
        finally
        {
            foreach (Tensor latent in latents) latent.Dispose();
        }
    }

    [Fact]
    public void TheSigmaScheduleMatchesDiffusers()
    {
        JsonElement schedules = Meta().GetProperty("schedules");
        foreach (JsonProperty entry in schedules.EnumerateObject())
        {
            string[] parts = entry.Name.Split('_');
            int tokens = int.Parse(parts[0]), steps = int.Parse(parts[1]);
            // The schedule as Flux2EditPipeline builds it; diffusers' float32 sigmas and timesteps, bit for bit.
            double mu = FlowMatchEulerDiscreteScheduler.EmpiricalMu(tokens, steps);
            FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMu(mu);
            scheduler.SetTimesteps(steps);

            Assert.Equal(entry.Value.GetProperty("mu").GetDouble(), mu);
            Assert.Equal(Floats(entry.Value, "sigmas"), scheduler.Sigmas());
            Assert.Equal(Floats(entry.Value, "timesteps"), scheduler.Timesteps.ToArray());
        }
    }

    private static float[] Floats(JsonElement schedule, string name) =>
        schedule.GetProperty(name).EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();

    private static SafeTensorsLoader Load(string fileName)
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, fileName));
        return loader;
    }

    private static SafeTensorsLoader Weights() => Load("weights.safetensors");

    private static SafeTensorsLoader Reference() => Load("reference.safetensors");

    /// <summary>The timestep sinusoid diffusers built for the sigma-0.6 call; the file header names the torch build.</summary>
    private static SafeTensorsLoader Sinusoid() => Load("timestep_sinusoid.safetensors");

    /// <summary>The edit pipeline over a tiny random VAE with an identity BatchNorm; the transformer stays the caller's.</summary>
    private sealed class TinyEditPipeline : IDisposable
    {
        public TinyEditPipeline(CpuBackend backend, Flux2Transformer transformer)
        {
            IrisZTestData.VaeWeights vaeWeights = new();
            VaeDecoder decoder = new(IrisZTestData.Vae);
            decoder.LoadWeights(vaeWeights);
            VaeEncoder encoder = new(IrisZTestData.Vae);
            encoder.LoadWeights(vaeWeights);
            Pipeline = new Flux2EditPipeline(backend, new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_4B), transformer, decoder,
                encoder, BnMean, BnVar, Tiny, [9, 18, 27]);
        }

        public Flux2EditPipeline Pipeline { get; }

        public Tensor BnMean { get; } = IrisZTestData.Filled(0f, IrisZTestData.Channels);

        public Tensor BnVar { get; } = IrisZTestData.Filled(1f, IrisZTestData.Channels);

        /// <summary>A packed latent as the pipeline's previews keep it.</summary>
        public Tensor Unpack(CpuBackend backend, Tensor packed) =>
            Flux2LatentOps.FromPackedTokens(backend, packed, 2, 3, BnMean, BnVar, 1e-4f, IrisZTestData.LatentChannels, 2);

        public void Dispose()
        {
            Pipeline.Dispose();
            BnMean.Dispose();
            BnVar.Dispose();
        }
    }

    private static JsonElement Meta() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json"))).RootElement;

    /// <summary>The tiny diffusers checkpoint read through the engine's own converter, as the recipe does. The loader backs the
    /// converted tensors, so the caller keeps it alive as long as the transformer.</summary>
    private static Flux2Transformer Transformer(SafeTensorsLoader weights)
    {
        Dictionary<string, Tensor> converted = new Flux2CheckpointConverter(IrisZTestData.Hidden, IrisZTestData.Mlp)
            .ConvertTransformer(weights.GetAllTensors());
        Flux2Transformer transformer = new(Tiny);
        transformer.LoadWeights(converted);
        return transformer;
    }

    private static Tensor Copy(Tensor source)
    {
        Tensor copy = new(source.Shape, DType.F32);
        source.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }

    private static Tensor Concat(CpuBackend backend, Tensor a, Tensor b)
    {
        Tensor joined = new(new TensorShape(1, a.Shape[1] + b.Shape[1], a.Shape[2]), DType.F32);
        backend.Concat(joined, [a, b], 1);
        return joined;
    }

    private static void AssertRelRms(string what, Tensor actual, Tensor expected, double tolerance)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
        double sum = 0, err = 0;
        for (int i = 0; i < e.Length; i++)
        {
            sum += (double)e[i] * e[i];
            err += (double)(a[i] - e[i]) * (a[i] - e[i]);
        }
        double rel = Math.Sqrt(err / Math.Max(sum, 1e-30));
        Assert.True(rel <= tolerance, $"{what}: relative RMS {rel:E2} against diffusers exceeds {tolerance:E0}");
    }
}
