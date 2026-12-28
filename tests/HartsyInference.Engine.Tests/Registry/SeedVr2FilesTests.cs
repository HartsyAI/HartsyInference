using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

[Collection("ModelsRootKnob")]
public sealed class SeedVr2FilesTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("hartsy-restore-").FullName;
    private readonly CatalogEntry _catalog = ModelCatalog.Find("seedvr2-3b")!;

    public SeedVr2FilesTests()
    {
        _ = EngineKnobs.ModelsRoot.Value;
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_root, recursive: true);
    }

    [Theory]
    [InlineData("pos_emb.pt")]
    [InlineData("pos_emb.safetensors")]
    public void LocalBundleNeedsNoCatalogDownloadsEvenWithTheDefaultModelId(string embeddingName)
    {
        string dit = Sibling("local.safetensors");
        string vae = Sibling("seedvr2_ema_vae_fp16.safetensors");
        Sibling("neg_emb.pt");
        string positive = Sibling(embeddingName);
        ModelSpec spec = ModelResolver.Resolve(_catalog.Id, dit, Modality.Restore);
        Assert.Empty(ModelDownloader.MissingAssets(_catalog, spec.LocalPath));
        Assert.Equal(new SeedVr2Files(dit, vae, positive), SeedVr2Files.Resolve(spec));
        Assert.Equal(SeedVr2Files.Resolve(spec), SeedVr2Files.Resolve(ModelResolver.Resolve(dit, null, Modality.Restore)));
        Assert.Equal(3, ModelDownloader.MissingAssets(_catalog).Count);
    }

    [Fact]
    public void ExplicitPathOverridesInstalledFilesAndFallsBackByRole()
    {
        string catalogDit = Install("transformer");
        string catalogVae = Install("vae");
        string localDit = Sibling("custom.pth");
        string localVae = Sibling("vae.safetensors");
        ModelSpec spec = ModelResolver.Resolve(_catalog.Id, localDit, Modality.Restore);
        Assert.Equal("embeddings", Assert.Single(ModelDownloader.MissingAssets(_catalog, localDit)).Role);
        string catalogEmbedding = Install("embeddings");
        SeedVr2Files partial = SeedVr2Files.Resolve(spec);
        Assert.Equal(new SeedVr2Files(localDit, localVae, catalogEmbedding), partial);
        string localEmbedding = Sibling("pos_emb.pt");
        Assert.Equal(new SeedVr2Files(localDit, localVae, localEmbedding), SeedVr2Files.Resolve(spec));
        Assert.NotEqual(partial, SeedVr2Files.Resolve(spec));

        Place(Path.Combine(Path.GetDirectoryName(catalogDit)!, "pos_emb.pt"));
        ModelSpec installed = ModelResolver.Resolve(_catalog.Id, null, Modality.Restore);
        Assert.Equal(new SeedVr2Files(catalogDit, catalogVae, catalogEmbedding), SeedVr2Files.Resolve(installed));
    }

    [Theory]
    [InlineData("neg_emb.pt")]
    [InlineData("negative_embedding.safetensors")]
    [InlineData("uncond_emb.pt")]
    public void NegativeEmbeddingCannotSatisfyThePositiveRole(string negative)
    {
        string dit = Sibling("local.pth");
        Sibling("vae.safetensors");
        Sibling(negative);
        Assert.Equal("embeddings", Assert.Single(ModelDownloader.MissingAssets(_catalog, dit)).Role);
        FileNotFoundException error = Assert.Throws<FileNotFoundException>(() =>
            SeedVr2Files.Resolve(ModelResolver.Resolve(_catalog.Id, dit, Modality.Restore)));
        Assert.Contains("positive embedding", error.Message);
    }

    [Fact]
    public void ReplacingAnySidecarAtTheSamePathInvalidatesTheWarmPipeline()
    {
        string dit = Sibling("local.safetensors");
        Sibling("vae.safetensors");
        string positive = Sibling("pos_emb.pt");
        ModelSpec spec = ModelResolver.Resolve(_catalog.Id, dit, Modality.Restore);
        SeedVr2Files original = SeedVr2Files.Resolve(spec);
        File.AppendAllText(positive, "v2");
        Assert.NotEqual(original, SeedVr2Files.Resolve(spec));
    }

    [Fact]
    public void EmptySidecarIsRejectedBeforeLoading()
    {
        string dit = Sibling("restore.safetensors");
        Sibling("vae.safetensors");
        string empty = Sibling("pos_emb.pt");
        File.WriteAllBytes(empty, []);
        InvalidDataException error = Assert.Throws<InvalidDataException>(() =>
            SeedVr2Files.Resolve(ModelResolver.Resolve(dit, null, Modality.Restore)));
        Assert.Contains(empty, error.Message);
    }

    private string Sibling(string name) => Place(Path.Combine(_root, "local", name));

    private string Install(string role) => Place(ModelDownloader.TargetPath(_catalog.Assets.Single(asset => asset.Role == role)));

    private static string Place(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, [1]);
        return path;
    }
}
