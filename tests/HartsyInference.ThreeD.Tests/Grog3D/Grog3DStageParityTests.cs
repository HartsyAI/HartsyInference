using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Sampling;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>Both Grog3D flow stages end to end on the tiny fixture flows against upstream's own run (<c>tools/parity/grog3d_stage_reference.py</c>, CPU, 6 steps of the released
/// sampler settings): one <see cref="TorchCompatibleNoise.Stream"/> seeded as <c>torch.manual_seed</c>, the structure latent from the stream's first draw, then the geometry latent
/// (a sparse flow with rescale 0.5, as released) from the next draw on the same stream.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DStageParityTests
{
    private const double Bound = 4e-6; // measured on the CPU: 1.0e-6 (structure), 4.8e-7 (geometry)

    private readonly ITestOutputHelper _output;

    public Grog3DStageParityTests(ITestOutputHelper output) => _output = output;

    private static FlowSamplerParams Sampler(float rescale, double rescaleT) => new()
    {
        Steps = 6, GuidanceStrength = 7.5f, GuidanceRescale = rescale, IntervalLow = 0.6, IntervalHigh = 1.0, RescaleT = rescaleT,
    };

    private static Grog3DPackedPoints Packed(Grog3DFixtureFile f, string name) => new(f.Floats($"scene.{name}.points"), f.Ints($"scene.{name}.lengths"));

    private static double RelativeRms(ReadOnlySpan<float> got, ReadOnlySpan<float> expected)
    {
        double diff = 0, reference = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            diff += Math.Pow(got[i] - expected[i], 2);
            reference += Math.Pow(expected[i], 2);
        }

        return Math.Sqrt(diff / reference);
    }

    [Fact]
    public void TheNoiseStream_GivesUpstreamsTwoDraws_TheStructureOneFirst()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        TorchCompatibleNoise.Stream stream = new(11);

        using Tensor ss = stream.Randn(new TensorShape([1L, 2, 4, 4, 4]));
        using Tensor geo = stream.Randn(new TensorShape(1, 20, 3));

        Assert.Equal(11f, f.Floats("params")[6]);
        Assert.True(RelativeRms(ss.AsReadOnlySpan<float>(), f.Floats("noise.ss")) < 1e-6);
        Assert.True(RelativeRms(geo.AsReadOnlySpan<float>(), f.Floats("noise.geo")) < 1e-6);
    }

    [Fact]
    public void TheStructureStage_AndThenTheGeometryStage_MatchUpstream_OnOneNoiseStream()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Grog3DFlowParityTests.Fixture ss = Grog3DFlowParityTests.Fixture.Open("ss");
        using Grog3DFlowParityTests.Fixture geo = Grog3DFlowParityTests.Fixture.Open("geo");
        using Tensor tokens = f.Tensor("scene.cond"), camera = f.Tensor("scene.camera_tokens");
        Grog3DSceneInput scene = new(tokens, camera, Packed(f, "ss"), Packed(f, "geo"));
        using CpuBackend backend = new();
        TorchCompatibleNoise.Stream stream = new(11);

        using Tensor latent = Grog3DStructureStage.SampleLatent(
            backend, () => ss.Weights(Grog3DFlowParityTests.Config(true, 2, 2)), scene, stream, Sampler(0.7f, 5.0), onStep: null, CancellationToken.None);
        int[] coords = f.Ints("geo.coords");
        Grog3DGeometryStage stage = new(
            "tiny geometry flow", _ => geo.Weights(Grog3DFlowParityTests.Config(false, 3, 3)), [0f, 0f, 0f], [1f, 1f, 1f], Grog3DFlowParityTests.Resolution);
        SparseTensor sample = stage.Sample(backend, scene, coords, stream, Sampler(0.5f, 3.0));
        using Tensor sparseFeats = sample.Feats;

        double structure = RelativeRms(latent.AsReadOnlySpan<float>(), f.Floats("ss.sample"));
        double geometry = RelativeRms(sparseFeats.AsReadOnlySpan<float>(), f.Floats("geo.sample"));
        _output.WriteLine($"structure latent: relative RMS {structure:E2}; geometry latent (sparse, rescale 0.5): relative RMS {geometry:E2}");
        Assert.True(structure < Bound, $"structure {structure:E2}");
        Assert.True(geometry < Bound, $"geometry {geometry:E2}");
    }

    [Fact]
    public void TheGeometryStage_RefusesMalformedCells_BeforeAnyWork()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Tensor tokens = f.Tensor("scene.cond"), camera = f.Tensor("scene.camera_tokens");
        Grog3DSceneInput scene = new(tokens, camera, Packed(f, "ss"), Packed(f, "geo"));
        using CpuBackend backend = new();
        bool opened = false;
        Grog3DGeometryStage stage = new("tiny geometry flow", _ => { opened = true; throw new InvalidOperationException(); }, [0f, 0f, 0f], [1f, 1f, 1f], 4);

        Assert.Throws<ArgumentException>(() => stage.Sample(backend, scene, [0, 1, 2], new TorchCompatibleNoise.Stream(1), Sampler(0.5f, 3.0)));
        Assert.Throws<ArgumentException>(() => stage.Sample(backend, scene, [], new TorchCompatibleNoise.Stream(1), Sampler(0.5f, 3.0)));
        Assert.False(opened);
    }
}
