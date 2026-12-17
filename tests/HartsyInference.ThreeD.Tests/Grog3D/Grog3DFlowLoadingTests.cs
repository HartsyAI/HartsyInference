using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The torch <c>.pt</c> state dict Grog3D's flows ship as, read with their architecture given in code: <c>Fixtures/grog3d_flow_tiny.pt</c> holds the structure flow's tiny weights
/// under the names of the real <c>ss_flow.pt</c> plus its complex64 <c>rope_phases</c> buffer, written by torch.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DFlowLoadingTests
{
    private readonly ITestOutputHelper _output;

    public Grog3DFlowLoadingTests(ITestOutputHelper output) => _output = output;

    private static readonly Trellis2PointConditioningConfig Conditioning = new()
    {
        PointChannels = 32, PointHeads = 2, PerceiverBlocks = 2, QueryFrequencies = 3, ResidualBlocks = 1, ConditioningWidth = 16, AdapterRank = 12,
        CameraChannels = 16, CameraHiddenChannels = 24,
    };

    private static readonly Trellis2FlowConfig Tiny = new()
    {
        Dense = true, Resolution = 4, InChannels = 2, OutChannels = 2, ModelChannels = 64, CondChannels = 32, NumBlocks = 2, NumHeads = 2, MlpRatio = 2.0,
        PointConditioning = Conditioning,
    };

    private static string Pt => Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", "grog3d_flow_tiny.pt");

    private static string Safetensors => Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", "grog3d_flow_tiny.safetensors");

    [Fact]
    public void ThePtFile_GivesTheTensorsOfTheSafetensorsFixture_AndSkipsTheRopeBuffer()
    {
        using Trellis2FlowWeights weights = Trellis2FlowWeights.LoadPickle(Pt, Tiny, DType.F32);
        using SafeTensorsLoader reference = new();
        reference.Load(Safetensors);

        Assert.DoesNotContain("rope_phases", weights.Tensors.Keys);
        Assert.Equal(90, weights.Tensors.Count);
        foreach (KeyValuePair<string, Tensor> entry in weights.Tensors)
        {
            using Tensor expected = reference.GetTensor("ss.w." + entry.Key);
            Assert.Equal(expected.Shape, entry.Value.Shape);
            Assert.True(expected.AsReadOnlySpan<float>().SequenceEqual(entry.Value.AsReadOnlySpan<float>()), $"{entry.Key} differs");
        }
    }

    [Fact]
    public void TheBlockLinears_CanBeHeldInSixteenBits_AndTheRestStaysF32()
    {
        using Trellis2FlowWeights weights = Trellis2FlowWeights.LoadPickle(Pt, Tiny, DType.F16);

        Assert.Equal(DType.F16, weights.Tensors["blocks.0.self_attn.to_qkv.weight"].DType);
        Assert.Equal(DType.F16, weights.Tensors["blocks.1.mlp.mlp.2.weight"].DType);
        Assert.Equal(DType.F32, weights.Tensors["blocks.0.self_attn.to_qkv.bias"].DType);
        Assert.Equal(DType.F32, weights.Tensors["t_embedder.mlp.0.weight"].DType);
        Assert.Equal(DType.F32, weights.Tensors["blocks.0.modulation"].DType);
    }

    [Fact]
    public void AnArchitectureTheFileDoesNotMatch_IsRefused()
    {
        Trellis2FlowConfig wider = Tiny with { ModelChannels = 96 };
        Trellis2FlowConfig deeper = Tiny with { NumBlocks = 3 };

        Assert.Throws<HartsyInferenceException>(() => Trellis2FlowWeights.LoadPickle(Pt, wider, DType.F32));
        Assert.Throws<HartsyInferenceException>(() => Trellis2FlowWeights.LoadPickle(Pt, deeper, DType.F32));
    }

    [Fact]
    public void AMissingFile_IsReported()
    {
        Assert.Throws<FileNotFoundException>(() => Trellis2FlowWeights.LoadPickle(Path.Combine(AppContext.BaseDirectory, "no_such_flow.pt"), Tiny));
    }

    [Fact]
    public void TheReleaseArchitectures_AreTheOnesOfConfigPy()
    {
        Trellis2FlowConfig ss = Grog3DRelease.StructureFlow, geo = Grog3DRelease.GeometryFlow;

        Assert.True(ss.Dense);
        Assert.False(geo.Dense);
        Assert.Equal((16, 8, 8), (ss.Resolution, ss.InChannels, ss.OutChannels));
        Assert.Equal((32, 32, 32), (geo.Resolution, geo.InChannels, geo.OutChannels));
        foreach (Trellis2FlowConfig c in new[] { ss, geo })
        {
            Assert.Equal((1536, 1024, 30, 12, 8192), (c.ModelChannels, c.CondChannels, c.NumBlocks, c.NumHeads, c.MlpHidden));
            Assert.NotNull(c.PointConditioning);
            c.Validate();
        }
    }

    [Fact]
    public void TheStoredRopePhases_OfTheFixture_EqualTheRebuiltTable_AndATamperedOrMisshapenBufferDoesNot()
    {
        using PytorchPickleLoader loader = new();
        loader.OpenLazy(Pt);
        using Tensor stored = loader.ReadTensor("rope_phases");

        double same = Trellis2FlowWeights.RopePhasesDifference(Tiny, stored);
        _output.WriteLine($"rope_phases {stored.DType} {stored.Shape}: worst difference to the rebuilt table {same:E2}");
        Assert.True(same <= Trellis2FlowWeights.RopePhasesTolerance);

        stored.AsSpan<float>()[100] += 1e-3f;
        Assert.True(Trellis2FlowWeights.RopePhasesDifference(Tiny, stored) >= 1e-3 - 1e-6);
        using Tensor wrong = new(new TensorShape(3, 5), DType.F32);
        Assert.True(double.IsPositiveInfinity(Trellis2FlowWeights.RopePhasesDifference(Tiny, wrong)));
    }

    [RealWeightsFact("GROG3D_TEX_FLOW")]
    [Trait("Category", "Integration")]
    public void TheReleaseTextureFlow_LoadsWithEveryTensorChecked_AsAFlowWith64InputChannels()
    {
        string path = Environment.GetEnvironmentVariable("GROG3D_TEX_FLOW")!;
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        using Trellis2FlowWeights weights = Trellis2FlowWeights.LoadPickle(path, Grog3DRelease.TextureFlow, DType.F16);
        using Trellis2TextureFlow flow = new(weights);
        _output.WriteLine($"tex_flow: {weights.Tensors.Count} tensors checked, {clock.Elapsed.TotalSeconds:F0} s; {flow.ConcatChannels} concatenated channels, {flow.LatentChannels} sampled");
        Assert.Equal(32, flow.ConcatChannels);
        Assert.Equal(32, flow.LatentChannels);
        Assert.Equal(706, weights.Tensors.Count);
    }

    [RealWeightsFact("GROG3D_SS_FLOW", "GROG3D_GEO_FLOW")]
    [Trait("Category", "Integration")]
    public void TheReleaseFlows_LoadWithEveryTensorChecked_AndTheStoredRopePhasesAreTheRebuiltOnes()
    {
        string ssPath = Environment.GetEnvironmentVariable("GROG3D_SS_FLOW")!, geoPath = Environment.GetEnvironmentVariable("GROG3D_GEO_FLOW")!;
        using (PytorchPickleLoader loader = new())
        {
            loader.OpenLazy(ssPath);
            using Tensor stored = loader.ReadTensor("rope_phases");
            double worst = Trellis2FlowWeights.RopePhasesDifference(Grog3DRelease.StructureFlow, stored);
            _output.WriteLine($"ss_flow rope_phases {stored.DType} {stored.Shape}: worst absolute difference to the rebuilt table {worst:E2}");
            Assert.True(worst <= Trellis2FlowWeights.RopePhasesTolerance);
        }

        using (PytorchPickleLoader geo = new())
        {
            geo.OpenLazy(geoPath);
            _output.WriteLine($"geo_flow has rope_phases: {geo.Descriptors.ContainsKey("rope_phases")}");
        }

        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        using (Trellis2FlowWeights ss = Trellis2FlowWeights.LoadPickle(ssPath, Grog3DRelease.StructureFlow, DType.F16))
        {
            _output.WriteLine($"ss_flow: {ss.Tensors.Count} tensors checked, {clock.Elapsed.TotalSeconds:F0} s");
            Assert.Equal(706, ss.Tensors.Count);
        }

        clock.Restart();
        using (Trellis2FlowWeights geo = Trellis2FlowWeights.LoadPickle(geoPath, Grog3DRelease.GeometryFlow, DType.F16))
        {
            _output.WriteLine($"geo_flow: {geo.Tensors.Count} tensors checked, {clock.Elapsed.TotalSeconds:F0} s");
            Assert.Equal(706, geo.Tensors.Count);
        }
    }
}
