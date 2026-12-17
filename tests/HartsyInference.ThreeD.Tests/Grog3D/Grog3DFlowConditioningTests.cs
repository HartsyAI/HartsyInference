using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Stages;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The scene inputs of a Grog3D flow as the stages compute them (<see cref="Grog3DFlowConditioning"/>), against the same upstream stage values as <see cref="Grog3DFlowParityTests"/>:
/// the packed context, the null context of guidance, and the adapter residual of a dense flow's every cell and of a sparse flow's occupied cells.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DFlowConditioningTests
{
    private const int Resolution = 4;

    private static readonly Trellis2PointConditioningConfig Conditioning = new()
    {
        PointChannels = 32, PointHeads = 2, PerceiverBlocks = 2, QueryFrequencies = 3, ResidualBlocks = 1, ConditioningWidth = 16, AdapterRank = 12,
        CameraChannels = 16, CameraHiddenChannels = 24,
    };

    [Theory]
    [InlineData("ss", true, 2)]
    [InlineData("geo", false, 3)]
    public void TheConditioning_IsWhatTheReferenceStagesGive(string prefix, bool dense, int channels)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", "grog3d_flow_tiny.safetensors"));
        Trellis2FlowConfig config = new()
        {
            Dense = dense, Resolution = Resolution, InChannels = channels, OutChannels = channels, ModelChannels = 64, CondChannels = 32, NumBlocks = 2, NumHeads = 2,
            MlpRatio = 2.0, PointConditioning = Conditioning,
        };
        Dictionary<string, Tensor> weightTensors = [];
        foreach (string key in loader.Descriptors.Keys)
        {
            if (key.StartsWith(prefix + ".w.", StringComparison.Ordinal) && !key.Contains("rope_phases", StringComparison.Ordinal))
            {
                weightTensors[key[(prefix.Length + 3)..]] = loader.GetTensor(key);
            }
        }

        using Trellis2FlowWeights weights = Trellis2FlowWeights.FromTensors(config, weightTensors);
        using Tensor tokens = loader.GetTensor(prefix + ".in.cond"), camera = loader.GetTensor(prefix + ".in.camera_tokens");
        using Tensor lengths = loader.GetTensor(prefix + ".in.lengths"), points = loader.GetTensor(prefix + ".in.points");
        int[] counts = [.. lengths.AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];
        Grog3DPackedPoints packed = new(points.AsReadOnlySpan<float>().ToArray(), counts);
        Grog3DSceneInput scene = new(tokens, camera, packed, packed);
        int[]? coords = null;
        if (!dense)
        {
            using Tensor c = loader.GetTensor(prefix + ".in.coords");
            coords = [.. c.AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];
        }

        using CpuBackend backend = new();
        using Grog3DFlowConditioning result = Grog3DFlowConditioning.Create(backend, weights, scene, packed, coords);

        using Tensor expectedContext = loader.GetTensor(prefix + ".ref.context"), expectedResidual = loader.GetTensor(prefix + ".ref.residual");
        Assert.Equal(expectedContext.ElementCount, result.Context.ElementCount);
        Assert.True(MaxAbs(result.Context, expectedContext) <= 1e-6, "context");
        Assert.Single(result.Residuals);
        Assert.Equal(expectedResidual.ElementCount, result.Residuals[0].ElementCount);
        Assert.True(MaxAbs(result.Residuals[0], expectedResidual) <= 1e-5, "residual");
        Assert.Equal(result.Context.Shape, result.NullContext.Shape);
        Assert.All(result.NullContext.AsReadOnlySpan<float>().ToArray(), v => Assert.Equal(0f, v));
    }

    [Fact]
    public void ACellOutsideTheLattice_IsRefused()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", "grog3d_flow_tiny.safetensors"));
        Trellis2FlowConfig config = new()
        {
            Dense = false, Resolution = Resolution, InChannels = 3, OutChannels = 3, ModelChannels = 64, CondChannels = 32, NumBlocks = 2, NumHeads = 2, MlpRatio = 2.0,
            PointConditioning = Conditioning,
        };
        Dictionary<string, Tensor> weightTensors = [];
        foreach (string key in loader.Descriptors.Keys)
        {
            if (key.StartsWith("geo.w.", StringComparison.Ordinal) && !key.Contains("rope_phases", StringComparison.Ordinal))
            {
                weightTensors[key[6..]] = loader.GetTensor(key);
            }
        }

        using Trellis2FlowWeights weights = Trellis2FlowWeights.FromTensors(config, weightTensors);
        using Tensor tokens = loader.GetTensor("geo.in.cond"), camera = loader.GetTensor("geo.in.camera_tokens");
        using Tensor lengths = loader.GetTensor("geo.in.lengths"), points = loader.GetTensor("geo.in.points");
        Grog3DPackedPoints packed = new(points.AsReadOnlySpan<float>().ToArray(), [.. lengths.AsReadOnlySpan<float>().ToArray().Select(v => (int)v)]);
        using CpuBackend backend = new();

        Assert.Throws<ArgumentException>(() => Grog3DFlowConditioning.Create(backend, weights, new Grog3DSceneInput(tokens, camera, packed, packed), packed, [0, 0, 0, Resolution]));
    }

    private static double MaxAbs(Tensor a, Tensor b)
    {
        ReadOnlySpan<float> x = a.AsReadOnlySpan<float>(), y = b.AsReadOnlySpan<float>();
        double max = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double d = Math.Abs(x[i] - y[i]);
            if (!(d <= max))
            {
                max = double.IsNaN(d) ? double.PositiveInfinity : d;
            }
        }

        return max;
    }
}
