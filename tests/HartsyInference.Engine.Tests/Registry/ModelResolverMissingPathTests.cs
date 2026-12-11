using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>An explicit model path that does not exist is an error, also when the catalog's own file is on disk: running that file instead would give
/// the caller another checkpoint's result without a word.</summary>
[Collection("ModelsRootKnob")]
public sealed class ModelResolverMissingPathTests : IDisposable
{
    private const string Id = "ideogram4";

    private readonly string _root = Directory.CreateTempSubdirectory("hartsy-resolver-missing-").FullName;
    private readonly string _catalogFile;

    public ModelResolverMissingPathTests()
    {
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
        ModelAsset asset = ModelDownloader.PrimaryAsset(ModelCatalog.Find(Id)!)!;
        _catalogFile = Path.Combine(_root, asset.TargetSubdir, Path.GetFileName(asset.RepoPath));
        Directory.CreateDirectory(Path.GetDirectoryName(_catalogFile)!);
        File.WriteAllBytes(_catalogFile, [0]);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void AMissingPathIsRefusedAndNamed()
    {
        string missing = Path.Combine(_root, "Stable-Diffusion", "not-downloaded.safetensors");
        ModelPathNotFoundException error = Assert.Throws<ModelPathNotFoundException>(() => ModelResolver.Resolve(Id, missing, Modality.Image));
        Assert.Contains(missing, error.Message);
        Assert.Equal(missing, error.FileName);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("  ")]
    public void NoPathStillUsesTheCatalogsFile(string? path) =>
        Assert.Equal(Path.GetFullPath(_catalogFile), ModelResolver.Resolve(Id, path, Modality.Image).LocalPath);

    [Fact]
    public void AnExistingPathWinsOverTheCatalog()
    {
        string other = Path.Combine(_root, "other.safetensors");
        File.WriteAllBytes(other, [0]);
        Assert.Equal(other, ModelResolver.Resolve(Id, other, Modality.Image).LocalPath);
        Assert.Equal(_root, ModelResolver.Resolve(Id, _root, Modality.Image).LocalPath);
    }
}
