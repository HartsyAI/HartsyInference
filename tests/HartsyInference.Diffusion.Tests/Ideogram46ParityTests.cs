using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Parity of the Ideogram 4.6 dev core (transformer with reference images, sequence layout, reference token packing, schedule)
/// against the unmodified reference package. The fixture holds random tiny weights (BF16, so the reference ran on the exact values the
/// engine loads), the reference pipeline's own packed inputs, one forward per case and the result of its 12-step loop; regenerate with
/// <c>tests/python-reference/dump_ideogram46_tiny.py</c>. F32 CPU on both sides. Synthetic weights only: this says nothing about the
/// released checkpoint.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class Ideogram46ParityTests : IDisposable
{
    private const int GridH = 20, GridW = 16;
    private const float Timestep = 0.37f;

    // Relative RMS. The reference forms the RoPE angle in float32, which at output positions near 65536 is good to about 4e-3 rad; the
    // engine forms it in double. With the reference's angle in double too, the forwards agree to the float32 floor (ExactRope). As released,
    // the reference differs from its own exact-angle run by 1.4e-5 to 1.7e-5, and the engine differs from it by the same (Released).
    private const double ExactRope = 2e-6, Released = 2.5e-5;

    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ideogram46");
    private static readonly Dictionary<string, (int Text, (int Rows, int Columns)[] References)> Cases = new()
    {
        ["t2i"] = (8, []),
        ["one"] = (5, [(8, 8)]),
        ["two"] = (5, [(10, 8), (8, 12)]),
    };

    private static readonly Ideogram4Config Tiny = Ideogram4Config.V46 with
    {
        EmbDim = 64, NumLayers = 2, NumHeads = 2, IntermediateSize = 96, AdalnDim = 16, LlmFeaturesDim = 24, MropeSection = (6, 5, 5),
    };

    private readonly IDisposable _f32 = KnobProfile.Create("ideogram46-parity").With(EngineKnobs.DitF16, false).Push();
    private readonly CpuBackend _backend = new();
    private readonly SafeTensorsLoader _weights = new();
    private readonly SafeTensorsLoader _reference = new();

    public Ideogram46ParityTests()
    {
        _weights.Load(Path.Combine(Dir, "weights.safetensors"));
        _reference.Load(Path.Combine(Dir, "reference.safetensors"));
    }

    [Theory]
    [InlineData("t2i")]
    [InlineData("one")]
    [InlineData("two")]
    public void TheForwardMatchesTheReference(string name)
    {
        using Ideogram4Transformer transformer = Load();
        using Inputs inputs = InputsFor(name);
        using Tensor velocity = transformer.Forward(_backend, inputs.Features, inputs.Noise, Timestep, inputs.Positions, inputs.Roles,
            attentionMask: null, referenceTokens: inputs.References);
        AssertRelRms(name, velocity, $"{name}.velocity_exact_rope", ExactRope);
        AssertRelRms(name, velocity, $"{name}.velocity", Released);
    }

    [Fact]
    public void ImageProjectionsAndCachedReferencesFollowTheBlockPrecision()
    {
        using IDisposable mode = KnobProfile.Create("ideogram46-mixed").With(EngineKnobs.DitF16, true).Push();
        // Isolate input, prefix caching and output from the GPU-only F16 attention kernels.
        using Ideogram4Transformer transformer = new(Tiny with { NumLayers = 0 });
        Dictionary<string, Tensor> weights = _weights.GetAllTensors();
        transformer.LoadWeights(weights);
        using Inputs inputs = InputsFor("two");
        int length = inputs.Roles.Length;
        using Tensor mask = new(new TensorShape(1, 1, length, length), DType.F32);
        List<Tensor> ordinary = [];
        IBackend backend = ForwardingBackend.Create(_backend, (_, _, weight, _) =>
        {
            ordinary.Add(weight);
            return false;
        });

        Check(null, mixed: true, rebuild: true);
        Check(null, mixed: true, rebuild: false);
        Check(mask, mixed: false, rebuild: true);
        Check(mask, mixed: false, rebuild: false);
        Check(null, mixed: true, rebuild: true);

        void Check(Tensor? attentionMask, bool mixed, bool rebuild)
        {
            ordinary.Clear();
            using Tensor velocity = transformer.Forward(backend, inputs.Features, inputs.Noise, Timestep, inputs.Positions, inputs.Roles,
                attentionMask, referenceTokens: inputs.References);
            Assert.Equal(mixed, ordinary.Contains(weights["input_proj.weight"]));
            Assert.Equal(mixed, ordinary.Contains(weights["final_layer.linear.weight"]));
            Assert.Equal(rebuild, ordinary.Contains(weights["llm_cond_proj.weight"]));
            Assert.Equal(mixed && rebuild, ordinary.Contains(weights[Ideogram4Config.ReferenceMarker]));
        }
    }

    [Fact]
    public void FloatingAttentionLeavesTheFeedForwardProjectionsEligibleForInt8()
    {
        using Ideogram4Transformer transformer = new(Tiny);
        Dictionary<string, Tensor> weights = _weights.GetAllTensors();
        transformer.LoadWeights(weights);
        using Inputs inputs = InputsFor("two");
        Dictionary<Tensor, bool> ordinary = new();
        IBackend backend = _backend;
        backend = ForwardingBackend.Create(_backend, (output, input, weight, _) =>
        {
            Assert.False(F32ProjectionScope.RequiresF32(backend, input.DType, weight.DType));
            ordinary[weight] = F32ProjectionScope.PreservesFloatingInputs(backend, input.DType, output.DType);
            return false;
        });
        using Tensor velocity = transformer.Forward(backend, inputs.Features, inputs.Noise, Timestep, inputs.Positions, inputs.Roles,
            attentionMask: null, referenceTokens: inputs.References);
        AssertRelRms("two", velocity, "two.velocity_exact_rope", ExactRope);
        Assert.DoesNotContain(weights["input_proj.weight"], ordinary.Keys);
        Assert.DoesNotContain(weights[Ideogram4Config.ReferenceMarker], ordinary.Keys);
        Assert.DoesNotContain(weights["final_layer.linear.weight"], ordinary.Keys);
        for (int i = 0; i < Tiny.NumLayers; i++)
        {
            Assert.True(ordinary[weights[$"layers.{i}.attention.qkv.weight"]]);
            Assert.True(ordinary[weights[$"layers.{i}.attention.o.weight"]]);
            Assert.False(ordinary[weights[$"layers.{i}.feed_forward.w2.weight"]]);
        }
    }

    [Theory]
    [InlineData("t2i")]
    [InlineData("two")]
    public void TheTwelveStepLoopMatchesTheReference(string name)
    {
        using Ideogram4Transformer transformer = Load();
        using Inputs inputs = InputsFor(name);
        Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.V46Turbo12;
        LogitNormalSchedule schedule = LogitNormalSchedule.ForResolution(GridH * 16, GridW * 16, preset.Mu, preset.Std, preset.Alpha);
        float[] grid = LogitNormalSchedule.MakeStepIntervals(preset.NumSteps);
        using Tensor z = new(inputs.Noise.Shape, DType.F32);
        inputs.Noise.AsReadOnlySpan<float>().CopyTo(z.AsSpan<float>());
        for (int i = preset.NumSteps - 1; i >= 0; i--)
        {
            float t = schedule.Map(grid[i + 1]);
            using Tensor velocity = transformer.Forward(_backend, inputs.Features, z, t, inputs.Positions, inputs.Roles,
                attentionMask: null, referenceTokens: inputs.References);
            float delta = schedule.Map(grid[i]) - t;
            Span<float> latent = z.AsSpan<float>();
            ReadOnlySpan<float> v = velocity.AsReadOnlySpan<float>();
            for (int e = 0; e < latent.Length; e++) latent[e] += v[e] * delta;
        }
        AssertRelRms(name, z, $"{name}.denoised", Released);
    }

    [Theory]
    [InlineData("t2i")]
    [InlineData("one")]
    [InlineData("two")]
    public void RolesAndPositionsMatchTheReference(string name)
    {
        using Inputs inputs = InputsFor(name);
        using Tensor roles = _reference.GetTensor($"{name}.indicator");
        using Tensor positions = _reference.GetTensor($"{name}.position_ids");
        Assert.Equal(roles.AsReadOnlySpan<int>().ToArray(), inputs.Roles);
        Assert.Equal(positions.Shape, inputs.Positions.Shape);
        Assert.Equal(positions.AsReadOnlySpan<int>().ToArray(), inputs.Positions.AsReadOnlySpan<float>().ToArray().Select(p => (int)p));
    }

    [Theory]
    [InlineData(1024)]
    [InlineData(2048)]
    [InlineData(4096)]
    public void TheScheduleMatchesTheReference(int side)
    {
        Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.ByName("V4_6_TURBO_12");
        LogitNormalSchedule schedule = LogitNormalSchedule.ForResolution(side, side, preset.Mu, preset.Std, preset.Alpha);
        float[] grid = LogitNormalSchedule.MakeStepIntervals(preset.NumSteps);
        using Tensor expected = _reference.GetTensor($"schedule.{side}");
        ReadOnlySpan<float> times = expected.AsReadOnlySpan<float>();
        Assert.Equal(grid.Length, times.Length);
        for (int i = 0; i < grid.Length; i++)
            Assert.True(Math.Abs(schedule.Map(grid[i]) - times[i]) <= 2e-7f, $"step {i}: {schedule.Map(grid[i])} against {times[i]}");
    }

    [Fact]
    public void AReferenceTokenRoundTripsThroughTheOutputTokenPacking()
    {
        // Four 2 x 2 output tokens and one 4 x 4 reference token normalize the same latent pixels with the same constants.
        using Tensor latent = _reference.GetTensor("one.reference_latent.0");
        using Tensor coarse = Ideogram4LatentOps.PatchifyToTokens(latent, 8, 8, 4);
        Ideogram4LatentOps.ApplyInverseLatentNorm(coarse, 4);
        using Tensor normalized = Ideogram4LatentOps.Unpatchify(coarse, 8, 8, 4);
        using Tensor fine = Ideogram4LatentOps.PatchifyToTokens(normalized, 16, 16, 2);
        Ideogram4LatentOps.ApplyLatentNorm(fine);
        using Tensor back = Ideogram4LatentOps.Unpatchify(fine, 16, 16, 2);
        AssertRelRms("round trip", back, "one.reference_latent.0", 2e-7);
    }

    [Fact]
    public void WeightsOfTheOtherGenerationAreRefused()
    {
        Dictionary<string, Tensor> weights = _weights.GetAllTensors();
        using Ideogram4Transformer four = new(Tiny with { RefInChannels = 0 });
        Assert.Contains("4.6", Assert.Throws<InvalidDataException>(() => four.LoadWeights(weights)).Message);
        weights.Remove(Ideogram4Config.ReferenceMarker);
        using Ideogram4Transformer fourSix = new(Tiny);
        Assert.Contains(Ideogram4Config.ReferenceMarker, Assert.Throws<InvalidDataException>(() => fourSix.LoadWeights(weights)).Message);
    }

    [Fact]
    public void RolesThatDoNotMarkTheReferenceRowsAreRefused()
    {
        using Ideogram4Transformer transformer = Load();
        using Inputs inputs = InputsFor("one");
        int text = Cases["one"].Text;
        int[] shifted = [.. inputs.Roles];
        (shifted[text - 1], shifted[text]) = (shifted[text], shifted[text - 1]);
        int[] extra = [.. inputs.Roles];
        extra[^1] = Ideogram4SequenceLayout.ReferenceImage;
        foreach (int[] roles in new[] { shifted, extra })
        {
            Assert.Throws<ArgumentException>(() => transformer.Forward(_backend, inputs.Features, inputs.Noise, Timestep, inputs.Positions, roles,
                attentionMask: null, referenceTokens: inputs.References));
        }
    }

    [Fact]
    public void AGridThatDoesNotFitTheTensorIsRefused()
    {
        using Tensor latent = _reference.GetTensor("one.reference_latent.0");
        using Tensor tokens = Ideogram4LatentOps.PatchifyToTokens(latent, 16, 16, 2);
        Assert.Throws<ArgumentException>(() => Ideogram4LatentOps.PatchifyToTokens(latent, 16, 15, 2));
        Assert.Throws<ArgumentException>(() => Ideogram4LatentOps.Unpatchify(tokens, 17, 16, 2));
    }

    [Fact]
    public void ChangingOnlyTheReferencesRebuildsTheCachedConditioning()
    {
        using Ideogram4Transformer transformer = Load();
        using Inputs inputs = InputsFor("one");
        using Tensor blank = new(inputs.References!.Shape, DType.F32);
        blank.AsSpan<float>().Clear();
        using Tensor other = transformer.Forward(_backend, inputs.Features, inputs.Noise, Timestep, inputs.Positions, inputs.Roles,
            attentionMask: null, referenceTokens: blank);
        using Tensor velocity = transformer.Forward(_backend, inputs.Features, inputs.Noise, Timestep, inputs.Positions, inputs.Roles,
            attentionMask: null, referenceTokens: inputs.References);
        Assert.True(RelRms(other, velocity) > 1e-3);
        AssertRelRms("second request", velocity, "one.velocity_exact_rope", ExactRope);
    }

    public void Dispose()
    {
        _reference.Dispose();
        _weights.Dispose();
        _backend.Dispose();
        _f32.Dispose();
    }

    private Ideogram4Transformer Load()
    {
        Ideogram4Transformer transformer = new(Tiny);
        transformer.LoadWeights(_weights.GetAllTensors());
        return transformer;
    }

    /// <summary>One case's inputs, with the layout and the reference tokens built by the engine from the saved VAE latents.</summary>
    private Inputs InputsFor(string name)
    {
        (int text, (int Rows, int Columns)[] grids) = Cases[name];
        Tensor? references = null;
        if (grids.Length > 0)
        {
            references = new Tensor(new TensorShape(1, grids.Sum(g => g.Rows * g.Columns), 512), DType.F32);
            int offset = 0;
            for (int i = 0; i < grids.Length; i++)
            {
                using Tensor latent = _reference.GetTensor($"{name}.reference_latent.{i}");
                using Tensor tokens = Ideogram4LatentOps.PatchifyToTokens(latent, grids[i].Rows, grids[i].Columns, Tiny.RefPatchSize);
                Ideogram4LatentOps.ApplyInverseLatentNorm(tokens, Tiny.RefPatchSize);
                tokens.AsReadOnlySpan<float>().CopyTo(references.AsSpan<float>()[offset..]);
                offset += (int)tokens.ElementCount;
            }
            AssertRelRms($"{name} reference tokens", references, $"{name}.reference_tokens", 1e-7);
        }
        int referenceTokens = references is null ? 0 : (int)references.Shape[1];
        return new Inputs(_reference.GetTensor($"{name}.features"), _reference.GetTensor($"{name}.noise"), references,
            Ideogram4SequenceLayout.BuildPositionIds(text, grids, GridH, GridW),
            Ideogram4SequenceLayout.BuildIndicator(text, referenceTokens, GridH * GridW));
    }

    private void AssertRelRms(string what, Tensor actual, string expectedKey, double tolerance)
    {
        using Tensor expected = _reference.GetTensor(expectedKey);
        double rel = RelRms(actual, expected);
        Assert.True(rel <= tolerance, $"{what}: relative RMS {rel:E2} against the reference exceeds {tolerance:E0}");
    }

    private static double RelRms(Tensor actual, Tensor expected)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
        double sum = 0, err = 0;
        for (int i = 0; i < e.Length; i++)
        {
            sum += (double)e[i] * e[i];
            err += (double)(a[i] - e[i]) * (a[i] - e[i]);
        }
        return Math.Sqrt(err / Math.Max(sum, 1e-30));
    }

    private sealed record Inputs(Tensor Features, Tensor Noise, Tensor? References, Tensor Positions, int[] Roles) : IDisposable
    {
        public void Dispose()
        {
            Features.Dispose();
            Noise.Dispose();
            References?.Dispose();
            Positions.Dispose();
        }
    }
}
