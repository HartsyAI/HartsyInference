using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.PyTorch;

/// <summary>Real-weight load of the CoLa3D SS flow checkpoint (complex RoPE buffer). Skipped without
/// Models/CoLa3D/ss_flow_q8.pt above the test directory; required under HARTSY_REQUIRE_REAL_WEIGHTS=1.</summary>
[Trait("Category", "Integration")]
public sealed class CoLa3DCheckpointLoadTests
{
    private const string Checkpoint = "CoLa3D/ss_flow_q8.pt";

    [ModelsDirectoryFact(Checkpoint)]
    public void SsFlowQ8_LoadsAllTensorsAndReadsComplexRopePhasesAsRealPairs()
    {
        string? path = ModelsDirectoryFactAttribute.Find(Checkpoint);
        // Reached without the file only under HARTSY_REQUIRE_REAL_WEIGHTS=1, where the missing file must fail.
        Assert.NotNull(path);

        PytorchPickleLoader loader = new();
        loader.Load(path);

        Assert.Equal(641, loader.Descriptors.Count);
        Assert.Equal(0, loader.SkippedTensorCount);
        PytorchTensorDescriptor rope = loader.Descriptors["rope_phases"];
        Assert.Equal(DType.F32, rope.DType);
        Assert.Equal(new TensorShape(4096, 64, 2), rope.Shape);
    }
}
