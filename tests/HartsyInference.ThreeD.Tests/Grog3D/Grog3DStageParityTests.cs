using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Sampling;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>Both Grog3D flow stages end to end on the tiny fixture flows against upstream's own run (<c>tools/parity/grog3d_stage_reference.py</c>, CPU, 6 steps of the released
/// sampler settings): the structure latent from the scene noise's first draw, then the geometry latent (a sparse flow with rescale 0.5, as released) from the draw that follows it,
/// de-standardised with values that are not the identity. The noise object must give each draw the same on every request, so a retry or the geometry stage alone never shifts it.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DStageParityTests
{
    private const double Bound = 4e-6; // measured on the CPU: 1.0e-6 (structure), 4.8e-7 (geometry)
    private const int Seed = 11;
    private static readonly float[] Mean = [0.3f, -0.2f, 0.5f], Std = [1.7f, 0.6f, 2.2f];

    private readonly ITestOutputHelper _output;

    public Grog3DStageParityTests(ITestOutputHelper output) => _output = output;

    private static Grog3DSceneNoise Noise() => new(Seed, new TensorShape([1L, 2, 4, 4, 4]));

    private static FlowSamplerParams Sampler(float rescale, double rescaleT) => new()
    {
        Steps = 6, GuidanceStrength = 7.5f, GuidanceRescale = rescale, IntervalLow = 0.6, IntervalHigh = 1.0, RescaleT = rescaleT,
    };

    private static Grog3DPackedPoints Packed(Grog3DFixtureFile f, string name) => new(f.Floats($"scene.{name}.points"), f.Ints($"scene.{name}.lengths"));

    private static Grog3DGeometryStage GeometryStage(Grog3DFlowParityTests.Fixture geo) => new(
        "tiny geometry flow", _ => geo.Weights(Grog3DFlowParityTests.Config(false, 3, 3)), Mean, Std, Grog3DFlowParityTests.Resolution);

    private static double RelativeRms(ReadOnlySpan<float> got, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, got.Length);
        double diff = 0, reference = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            diff += Math.Pow(got[i] - expected[i], 2);
            reference += Math.Pow(expected[i], 2);
        }

        return Math.Sqrt(diff / reference);
    }

    /// <summary>Upstream's geometry latent de-standardised: the stage's result is <c>sample * std + mean</c> per channel.</summary>
    private static float[] Destandardised(float[] sample)
    {
        float[] expected = new float[sample.Length];
        for (int i = 0; i < sample.Length; i++)
        {
            expected[i] = (sample[i] * Std[i % 3]) + Mean[i % 3];
        }

        return expected;
    }

    private static (Grog3DFixtureFile File, Grog3DFlowParityTests.Fixture Ss, Grog3DFlowParityTests.Fixture Geo, Grog3DSceneInput Scene, Tensor Tokens, Tensor Camera) Open()
    {
        Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        Tensor tokens = f.Tensor("scene.cond"), camera = f.Tensor("scene.camera_tokens");
        return (f, Grog3DFlowParityTests.Fixture.Open("ss"), Grog3DFlowParityTests.Fixture.Open("geo"), new Grog3DSceneInput(tokens, camera, Packed(f, "ss"), Packed(f, "geo")), tokens, camera);
    }

    private static Tensor StructureLatent(
        Grog3DFlowParityTests.Fixture ss, Grog3DSceneInput scene, Grog3DSceneNoise noise, Action<int>? onStep = null, CancellationToken cancellationToken = default)
    {
        using CpuBackend backend = new();
        return Grog3DStructureStage.SampleLatent(
            backend, () => ss.Weights(Grog3DFlowParityTests.Config(true, 2, 2)), scene, noise, Sampler(0.7f, 5.0), onStep, cancellationToken);
    }

    [Fact]
    public void TheSceneNoise_GivesUpstreamsTwoDraws_AndTheSameOnEveryRequest()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        Grog3DSceneNoise noise = Noise();
        TensorShape geometryShape = new([20L, 3]);

        using Tensor geometryFirst = noise.Geometry(geometryShape);   // asked before the structure draw: the geometry stage alone
        using Tensor ss = noise.Structure(noise.StructureShape);
        using Tensor geometry = noise.Geometry(geometryShape);
        using Tensor ssAgain = noise.Structure(noise.StructureShape);

        Assert.Equal(Seed, (int)f.Floats("params")[6]);
        Assert.True(RelativeRms(ss.AsReadOnlySpan<float>(), f.Floats("noise.ss")) < 1e-6);
        Assert.True(RelativeRms(geometry.AsReadOnlySpan<float>(), f.Floats("noise.geo")) < 1e-6);
        Assert.True(ss.AsReadOnlySpan<float>().SequenceEqual(ssAgain.AsReadOnlySpan<float>()));
        Assert.True(geometry.AsReadOnlySpan<float>().SequenceEqual(geometryFirst.AsReadOnlySpan<float>()));
        Assert.Throws<ArgumentException>(() => noise.Structure(new TensorShape([1L, 2, 4, 4, 8])));
    }

    [Fact]
    public void TheStructureStage_AndThenTheGeometryStage_MatchUpstream_OnTheSceneNoise()
    {
        (Grog3DFixtureFile f, Grog3DFlowParityTests.Fixture ss, Grog3DFlowParityTests.Fixture geo, Grog3DSceneInput scene, Tensor tokens, Tensor camera) = Open();
        using (f) using (ss) using (geo) using (tokens) using (camera)
        {
            Grog3DSceneNoise noise = Noise();
            using CpuBackend backend = new();

            using Tensor latent = StructureLatent(ss, scene, noise);
            SparseTensor sample = GeometryStage(geo).Sample(backend, scene, f.Ints("geo.coords"), noise, Sampler(0.5f, 3.0));
            using Tensor sparseFeats = sample.Feats;

            double structure = RelativeRms(latent.AsReadOnlySpan<float>(), f.Floats("ss.sample"));
            double geometry = RelativeRms(sparseFeats.AsReadOnlySpan<float>(), Destandardised(f.Floats("geo.sample")));
            _output.WriteLine($"structure latent: relative RMS {structure:E2}; geometry latent (sparse, rescale 0.5, de-standardised): relative RMS {geometry:E2}");
            Assert.True(structure < Bound, $"structure {structure:E2}");
            Assert.True(geometry < Bound, $"geometry {geometry:E2}");
        }
    }

    [Fact]
    public void TheGeometryStage_AloneAndAfterACancelledStructureRun_GivesUpstreamsLatent()
    {
        (Grog3DFixtureFile f, Grog3DFlowParityTests.Fixture ss, Grog3DFlowParityTests.Fixture geo, Grog3DSceneInput scene, Tensor tokens, Tensor camera) = Open();
        using (f) using (ss) using (geo) using (tokens) using (camera)
        {
            Grog3DSceneNoise noise = Noise();
            using CpuBackend backend = new();
            using CancellationTokenSource cancel = new();

            // the structure stage is cancelled after its second step and then retried: the retry draws the structure noise again, not the geometry noise
            Assert.Throws<OperationCanceledException>(() => StructureLatent(ss, scene, noise, step => { if (step == 2) { cancel.Cancel(); } }, cancel.Token));
            using Tensor retried = StructureLatent(ss, scene, noise);
            SparseTensor aloneSample = GeometryStage(geo).Sample(backend, scene, f.Ints("geo.coords"), noise, Sampler(0.5f, 3.0));   // no structure stage ran with this noise object
            using Tensor alone = aloneSample.Feats;

            Assert.True(RelativeRms(retried.AsReadOnlySpan<float>(), f.Floats("ss.sample")) < Bound);
            Assert.True(RelativeRms(alone.AsReadOnlySpan<float>(), Destandardised(f.Floats("geo.sample"))) < Bound);
        }
    }

    [Fact]
    public void ACancelledGeometryStage_StopsBetweenSteps_AndTheGeometryStageRefusesMalformedCells_BeforeAnyWork()
    {
        (Grog3DFixtureFile f, Grog3DFlowParityTests.Fixture ss, Grog3DFlowParityTests.Fixture geo, Grog3DSceneInput scene, Tensor tokens, Tensor camera) = Open();
        using (f) using (ss) using (geo) using (tokens) using (camera)
        {
            using CpuBackend backend = new();
            using CancellationTokenSource cancel = new();
            Grog3DGeometryStage stage = GeometryStage(geo);
            int[] coords = f.Ints("geo.coords");

            Assert.Throws<OperationCanceledException>(() => stage.Sample(backend, scene, coords, Noise(), Sampler(0.5f, 3.0), step => { if (step == 1) { cancel.Cancel(); } }, cancel.Token));

            bool opened = false;
            Grog3DGeometryStage unopened = new("tiny geometry flow", _ => { opened = true; throw new InvalidOperationException(); }, Mean, Std, 4);
            Assert.Throws<ArgumentException>(() => unopened.Sample(backend, scene, [0, 1, 2], Noise(), Sampler(0.5f, 3.0)));
            Assert.Throws<ArgumentException>(() => unopened.Sample(backend, scene, [], Noise(), Sampler(0.5f, 3.0)));
            Assert.False(opened);
        }
    }
}
