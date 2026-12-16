using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Vision;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The Depth Anything 3 rows download only their own checkpoint, and a checkpoint is told from its own tensors.</summary>
public sealed class Da3CatalogTests
{
    [Theory]
    [InlineData("da3-s", "depth-anything/DA3-SMALL", "Vision/DA3-SMALL", "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf")]
    [InlineData("da3-b", "depth-anything/DA3-BASE", "Vision/DA3-BASE", "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5")]
    public void EachRowListsItsOwnCheckpointOnlyWithItsPin(string id, string repo, string folder, string sha256)
    {
        CatalogEntry entry = ModelCatalog.Find(id)!;

        Assert.Equal(Modality.Vision, entry.Modality);
        Assert.True(entry.CliDrivable);
        ModelAsset asset = Assert.Single(entry.Assets);
        Assert.Equal((repo, "model.safetensors", folder, sha256), (asset.Repo, asset.RepoPath, asset.TargetSubdir, asset.Sha256));
    }

    [Theory]
    [InlineData("da3-mono-l", "depth-anything/DA3MONO-LARGE", "Vision/DA3-MONO-LARGE", "7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960")]
    [InlineData("da3-metric-l", "depth-anything/DA3METRIC-LARGE", "Vision/DA3-METRIC-LARGE", "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776")]
    public void EachSingleViewRowListsItsOwnCheckpointOnlyWithItsPin(string id, string repo, string folder, string sha256)
    {
        CatalogEntry entry = ModelCatalog.Find(id)!;

        Assert.Equal(Modality.Vision, entry.Modality);
        Assert.True(entry.CliDrivable);
        ModelAsset asset = Assert.Single(entry.Assets);
        Assert.Equal((repo, "model.safetensors", folder, sha256), (asset.Repo, asset.RepoPath, asset.TargetSubdir, asset.Sha256));
    }

    [Theory]
    [InlineData(768, true)]
    [InlineData(1536, true)]
    [InlineData(2048, false)]   // the large size is not a row
    public void TheHeadNormWidthNamesASupportedSize(int width, bool supported) =>
        Assert.Equal(supported, Da3Checkpoints.IsAnyViewDepthAnything3(Probe(width, withRayBlock: true)));

    [Fact]
    public void AMonoCheckpointOrAnotherModelIsNotAnAnyViewOne()
    {
        Assert.False(Da3Checkpoints.IsAnyViewDepthAnything3(Probe(768, withRayBlock: false)));
        Assert.False(Da3Checkpoints.IsAnyViewDepthAnything3(new CheckpointProbe(new HashSet<string>(), new Dictionary<string, TensorShape>(), new Dictionary<string, string>(), [])));
    }

    [Fact]
    public void ASingleViewCheckpointIsToldFromItsSkyDecoder_WhateverTheBackboneNames()
    {
        Assert.True(Da3Checkpoints.IsSingleViewDepthAnything3(SingleViewProbe(1024, withSky: true, withRayBlock: false)));
        Assert.False(Da3Checkpoints.IsSingleViewDepthAnything3(SingleViewProbe(1024, withSky: false, withRayBlock: false)));   // no sky decoder: another DPT model
        Assert.False(Da3Checkpoints.IsSingleViewDepthAnything3(SingleViewProbe(1024, withSky: true, withRayBlock: true)));    // a ray branch: an any-view model
        Assert.False(Da3Checkpoints.IsSingleViewDepthAnything3(SingleViewProbe(384, withSky: true, withRayBlock: false)));     // not the large size
        Assert.False(Da3Checkpoints.IsAnyViewDepthAnything3(SingleViewProbe(1024, withSky: true, withRayBlock: false)));
    }

    private static CheckpointProbe SingleViewProbe(int tokenWidth, bool withSky, bool withRayBlock)
    {
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal) { ["model.head.projects.0.weight"] = new TensorShape(256, tokenWidth, 1, 1) };
        if (withSky) shapes["model.head.scratch.sky_output_conv2.0.weight"] = new TensorShape(32, 128, 3, 3);
        if (withRayBlock) shapes["model.head.scratch.refinenet1_aux.out_conv.weight"] = new TensorShape(256, 256, 1, 1);
        return new CheckpointProbe(new HashSet<string>(shapes.Keys, StringComparer.Ordinal), shapes, new Dictionary<string, string>(), []);
    }

    private static CheckpointProbe Probe(int width, bool withRayBlock)
    {
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal) { ["model.head.norm.weight"] = new TensorShape(width) };
        if (withRayBlock) shapes["model.head.scratch.refinenet1_aux.out_conv.weight"] = new TensorShape(64, 64, 1, 1);
        return new CheckpointProbe(new HashSet<string>(shapes.Keys, StringComparer.Ordinal), shapes, new Dictionary<string, string>(), []);
    }
}
