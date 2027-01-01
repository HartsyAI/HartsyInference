using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.UniRig;
using HartsyInference.ThreeD.Pipelines;
using Xunit;

namespace HartsyInference.ThreeD.Tests.UniRig;

/// <summary>A UniRig checkpoint whose pickle was repacked to safetensors beside it (<c>model.ckpt</c> and <c>model.safetensors</c>): the same tensors under the same keys, read without a pickle.</summary>
public sealed class UniRigCheckpointRepackTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("unirig-repack-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private string WriteRepack(string relativePickle, string prefix = "state_dict.model.")
    {
        string pickle = Path.Combine(_folder, relativePickle);
        Directory.CreateDirectory(Path.GetDirectoryName(pickle)!);
        using Tensor weight = new(new TensorShape(2, 2), DType.F32);
        weight.AsSpan<float>().Fill(3f);
        using Tensor steps = new(new TensorShape(1), DType.I64);
        using Tensor outside = new(new TensorShape(1), DType.F32);
        SafeTensorsWriter.Save(Path.ChangeExtension(pickle, ".safetensors"), new Dictionary<string, Tensor>
        {
            [prefix + "mesh_encoder.weight"] = weight,
            [prefix + "mesh_encoder.norm.num_batches_tracked"] = steps,
            ["callbacks.ignored"] = outside,
        });
        return pickle;
    }

    [Theory]
    [InlineData("state_dict.model.")]
    [InlineData("model.")]
    public void Load_NormalizesThePrefixAndSkipsBatchNormCounters(string prefix)
    {
        string pickle = WriteRepack(UniRigPipeline.SkinCheckpoint, prefix);

        using UniRigCheckpoint checkpoint = UniRigCheckpoint.Load(pickle);

        KeyValuePair<string, Tensor> only = Assert.Single(checkpoint.Tensors);
        Assert.Equal("mesh_encoder.weight", only.Key);
        Assert.Equal([3f, 3f, 3f, 3f], only.Value.AsSpan<float>().ToArray());
    }

    [Fact]
    public void Load_RejectsConflictingPrefixAliases()
    {
        string file = Path.Combine(_folder, "skin.safetensors");
        using Tensor weight = new(new TensorShape(1), DType.F32);
        SafeTensorsWriter.Save(file, new Dictionary<string, Tensor>
        {
            ["model.mesh_encoder.weight"] = weight,
            ["state_dict.model.mesh_encoder.weight"] = weight,
        });
        Assert.Throws<HartsyInferenceException>(() => UniRigCheckpoint.Load(file));
    }

    [Fact]
    public void FlatComfyFilesAreFoundUnlessTheNestedInstallIsPresent()
    {
        string flat = WriteRepack("skeleton.safetensors", "model.");
        Assert.False(UniRigPipeline.AreCheckpointsAvailable(null));
        Assert.False(UniRigPipeline.AreCheckpointsAvailable(_folder));
        WriteRepack("skin.safetensors", "model.");
        Assert.True(UniRigPipeline.AreCheckpointsAvailable(_folder));
        using HartsyInference.Core.Backends.Cpu.CpuBackend backend = new();
        using UniRigPipeline pipeline = new(backend, _folder);
        Assert.Equal(flat, UniRigPipeline.FindCheckpoint(_folder, UniRigPipeline.SkeletonCheckpoint));
        string nested = WriteRepack(UniRigPipeline.SkeletonCheckpoint);
        Assert.Equal(Path.ChangeExtension(nested, ".safetensors"), UniRigPipeline.FindCheckpoint(_folder, UniRigPipeline.SkeletonCheckpoint));
        File.WriteAllBytes(Path.ChangeExtension(nested, ".safetensors"), []);
        Assert.False(UniRigPipeline.AreCheckpointsAvailable(_folder));
    }

    [Fact]
    public void ThePipelineAcceptsAFolderHoldingOnlyRepacks()
    {
        WriteRepack(UniRigPipeline.SkeletonCheckpoint);
        WriteRepack(UniRigPipeline.SkinCheckpoint);

        using HartsyInference.Core.Backends.Cpu.CpuBackend backend = new();

        _ = new UniRigPipeline(backend, _folder);
    }
}
