using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Sampling;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The Grog3D texture stage on the tiny fixture texture flow against upstream's own run (<c>tools/parity/grog3d_stage_reference.py</c>, CPU, 6 steps of the released texture sampler: guidance 3.0
/// inside (0.6, 0.9), no rescale): the noise is the first draw of a generator seeded with the run's seed, the standardised shape latent is concatenated at every step, the scene is the stage's own
/// (its tokens and points, not the geometry run's), and the result is de-standardised with values that are not the identity.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DTextureStageParityTests
{
    private const double Bound = 4e-6;
    private const int Seed = 11;
    private static readonly float[] Mean = [0.3f, -0.2f, 0.5f], Std = [1.7f, 0.6f, 2.2f];

    private readonly ITestOutputHelper _output;

    public Grog3DTextureStageParityTests(ITestOutputHelper output) => _output = output;

    private static FlowSamplerParams Sampler() => new()
    {
        Steps = 6, GuidanceStrength = 3.0f, GuidanceRescale = 0.0f, IntervalLow = 0.6, IntervalHigh = 0.9, RescaleT = 3.0,
    };

    private static Grog3DTextureStage Stage(Grog3DFlowParityTests.Fixture tex) => new("tiny texture flow", _ => tex.Weights(Grog3DFlowParityTests.Config(false, 6, 3)), Mean, Std);

    private static SparseTensor Shape(Grog3DFixtureFile f) => new(f.Tensor("tex.concat"), f.Ints("tex.coords"), Grog3DFlowParityTests.Resolution);

    private static Grog3DPackedPoints Points(Grog3DFixtureFile f) => new(f.Floats("tex.scene.points"), f.Ints("tex.scene.lengths"));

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

    [Fact]
    public void TheNoise_IsTheFirstDrawOfAGeneratorSeededWithTheRunsSeed()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Tensor noise = new TorchCompatibleNoise.Stream(Seed).Randn(new TensorShape([20L, 3]));
        Assert.True(RelativeRms(noise.AsReadOnlySpan<float>(), f.Floats("tex.noise")) < 1e-6);
    }

    [Fact]
    public void TheTextureStage_MatchesUpstream_WithTheShapeLatentConcatenated()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Grog3DFlowParityTests.Fixture tex = Grog3DFlowParityTests.Fixture.Open("tex");
        using Tensor tokens = f.Tensor("tex.scene.cond"), camera = f.Tensor("tex.scene.camera_tokens");
        using CpuBackend backend = new();
        SparseTensor shape = Shape(f);
        float[] before = shape.Feats.AsReadOnlySpan<float>().ToArray();

        SparseTensor sample = Stage(tex).Sample(backend, shape, tokens, camera, Points(f), Seed, Sampler());
        using Tensor feats = sample.Feats;

        float[] expected = f.Floats("tex.sample");
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = (expected[i] * Std[i % 3]) + Mean[i % 3];
        }

        double rms = RelativeRms(feats.AsReadOnlySpan<float>(), expected);
        _output.WriteLine($"texture latent (sparse, concat_cond, de-standardised): relative RMS {rms:E2}");
        Assert.True(rms < Bound, $"texture {rms:E2}");
        Assert.Equal(shape.Coords, sample.Coords);
        Assert.True(shape.Feats.AsReadOnlySpan<float>().SequenceEqual(before), "the shape latent is the caller's and is left as it was");
    }

    [Fact]
    public void WithoutTheShapeLatent_TheLatentIsNotUpstreams()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Grog3DFlowParityTests.Fixture tex = Grog3DFlowParityTests.Fixture.Open("tex");
        using Tensor tokens = f.Tensor("tex.scene.cond"), camera = f.Tensor("tex.scene.camera_tokens");
        using CpuBackend backend = new();
        using Tensor zeros = new(f.Tensor("tex.concat").Shape, DType.F32);
        zeros.AsSpan<float>().Clear();

        SparseTensor sample = Stage(tex).Sample(backend, new SparseTensor(zeros, f.Ints("tex.coords"), Grog3DFlowParityTests.Resolution), tokens, camera, Points(f), Seed, Sampler());
        using Tensor feats = sample.Feats;

        float[] expected = f.Floats("tex.sample");
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = (expected[i] * Std[i % 3]) + Mean[i % 3];
        }

        Assert.True(RelativeRms(feats.AsReadOnlySpan<float>(), expected) > 100 * Bound, "the concatenated shape latent must change the sample");
    }

    [Fact]
    public void ACancelledStage_StopsBetweenSteps_AndMalformedInputsAreRefused_BeforeAnyWork()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Grog3DFlowParityTests.Fixture tex = Grog3DFlowParityTests.Fixture.Open("tex");
        using Tensor tokens = f.Tensor("tex.scene.cond"), camera = f.Tensor("tex.scene.camera_tokens");
        using CpuBackend backend = new();
        using CancellationTokenSource cancel = new();
        Grog3DTextureStage stage = Stage(tex);

        Assert.Throws<OperationCanceledException>(
            () => stage.Sample(backend, Shape(f), tokens, camera, Points(f), Seed, Sampler(), step => { if (step == 1) { cancel.Cancel(); } }, cancel.Token));

        bool opened = false;
        Grog3DTextureStage unopened = new("tiny texture flow", _ => { opened = true; throw new InvalidOperationException(); }, Mean, Std);
        using Tensor feats = new(new TensorShape([2L, 3]), DType.F32);
        Assert.Throws<ArgumentException>(() => unopened.Sample(backend, new SparseTensor(feats, [0, 1, 2], 4), tokens, camera, Points(f), Seed, Sampler()));
        Assert.False(opened);
        Assert.Throws<ArgumentException>(() => new Grog3DTextureStage("x", _ => throw new InvalidOperationException(), [0f], [1f, 2f]));
    }

    /// <summary>Counts tensors disposed again after they were already disposed, on this thread only.</summary>
    private sealed class RepeatedDisposeCounter : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;

        public int Repeats { get; private set; }

        public override void OnCreated(Tensor tensor)
        {
        }

        public override void OnMaterializing(Tensor tensor)
        {
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (alreadyDisposed && Environment.CurrentManagedThreadId == _thread)
            {
                Repeats++;
            }
        }
    }

    [Fact]
    public void TheStage_DisposesEachTensorOnce_AndTheConditioningOnce()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Grog3DFlowParityTests.Fixture tex = Grog3DFlowParityTests.Fixture.Open("tex");
        using Tensor tokens = f.Tensor("tex.scene.cond"), camera = f.Tensor("tex.scene.camera_tokens");
        using CpuBackend backend = new();
        SparseTensor shape = Shape(f);
        RepeatedDisposeCounter counter = new();
        Tensor.LifetimeProbe = counter;
        try
        {
            SparseTensor sample = Stage(tex).Sample(backend, shape, tokens, camera, Points(f), Seed, Sampler());
            sample.Feats.Dispose();
        }
        finally
        {
            Tensor.LifetimeProbe = null;
        }

        Assert.Equal(0, counter.Repeats);
    }
}
