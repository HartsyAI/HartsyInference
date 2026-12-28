using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.Research.ActionMeshV2;
using Xunit;

namespace HartsyInference.ActionMeshV2.Tests;

public sealed class CheckpointTests
{
    [Fact]
    public void OpensAPinnedSafetensorsFileAndReleasesItOnDisposal()
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string file = Path.Combine(root.FullName, "model.safetensors");
        try
        {
            using Tensor tensor = new(new TensorShape(3), DType.F32);
            SafeTensorsWriter.Save(file, new Dictionary<string, Tensor> { ["weight"] = tensor });
            ActionMeshCheckpoint pin = new(".", new FileInfo(file).Length, ArtifactProvenance.HashFile(file)!);
            using CheckpointSource source = pin.Open(root.FullName);
            Assert.Equal(3, source.Weights["weight"].ElementCount);
        }
        finally
        {
            File.Delete(file);
            root.Delete();
        }
    }

    [Fact]
    public void RejectsASameSizeSwapBeforeOpeningTheContainer()
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string file = Path.Combine(root.FullName, "model.safetensors");
        try
        {
            File.WriteAllBytes(file, [1, 2, 3]);
            ActionMeshCheckpoint pin = new(".", 3, ArtifactProvenance.HashFile(file)!);
            File.WriteAllBytes(file, [1, 2, 4]);
            InvalidDataException ex = Assert.Throws<InvalidDataException>(() => pin.Open(root.FullName));
            Assert.Contains(pin.Sha256, ex.Message);
        }
        finally
        {
            File.Delete(file);
            root.Delete();
        }
    }

    [Fact]
    public void MissingComponentNamesTheExactManualPlacementAndResearchRestriction()
    {
        string root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        FileNotFoundException ex = Assert.Throws<FileNotFoundException>(() => ActionMeshCheckpoint.MeshCoupler.Open(root));
        Assert.Contains("mesh/coupler/model.safetensors", ex.Message);
        Assert.Contains("noncommercial", ex.Message);
        Assert.Contains(ActionMeshCheckpoint.Release, ex.Message);
    }
}
