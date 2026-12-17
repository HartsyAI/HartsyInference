using HartsyInference.Engine;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The Magenta RealTime 3 row and the live music modality: every file the stream reads is pinned to the release with its sha256
/// and lands in the repository's layout, and the modality has a CLI name and a models folder.</summary>
[Trait("Category", "Unit")]
public sealed class LiveMusicCatalogTests
{
    // sha256 of google/magenta-realtime-3 at d432ee58, from the downloaded release.
    private static readonly (string Path, string Sha256)[] Files =
    [
        ("checkpoints/mrt3_base.safetensors", "7cf961f6b16a21e51ed10832051a9a7f7147e0d869d54d16d040edb411ab1b96"),
        ("resources/spectrostream/decoder.safetensors", "0ac6f100a24945fb434783fde6acd7902ceaa8bca492ca317edfc75dd51c42dd"),
        ("resources/musiccoca/spm.model", "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca"),
        ("resources/musiccoca/text_encoder.tflite", "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272"),
        ("resources/musiccoca/mapper.tflite", "2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717"),
        ("resources/musiccoca/pretrained_vector_quantizer.tflite", "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444"),
    ];

    [Fact]
    public void TheRow_PinsEveryFileTheStreamReads_InTheRepositoryLayout()
    {
        CatalogEntry row = ModelCatalog.Find("magenta-rt3")!;

        Assert.Equal(Modality.LiveMusic, row.Modality);
        Assert.True(row.CliDrivable);
        Assert.Equal("CC-BY-4.0", row.Licence);
        Assert.Contains("credit Google", row.DisplayName);
        Assert.Equal(Files.Select(f => f.Path).Order(), row.Assets.Select(a => a.RepoPath).Order());
        Assert.All(row.Assets, a =>
        {
            Assert.Equal("google/magenta-realtime-3", a.Repo);
            Assert.Equal("d432ee581d834114ee99e1b11cca1b1d91f5b61b", a.Revision);
            Assert.Equal(Files.Single(f => f.Path == a.RepoPath).Sha256, a.Sha256);
            Assert.Equal($"Audio/magenta-realtime-3/{Path.GetDirectoryName(a.RepoPath)!.Replace('\\', '/')}", a.TargetSubdir);
            Assert.Equal(Path.GetFileName(a.RepoPath), a.FileName);
        });
        Assert.Equal("checkpoints/mrt3_base.safetensors", ModelDownloader.PrimaryAsset(row)!.RepoPath);
    }

    [Fact]
    public void TheLiveMusicModality_HasACliNameAndAModelsFolder()
    {
        Assert.Equal("live-music", Modalities.ToCliName(Modality.LiveMusic));
        Assert.True(Modalities.TryParse("live-music", out Modality parsed));
        Assert.Equal(Modality.LiveMusic, parsed);
        Assert.True(Modalities.TryParse("livemusic", out parsed));
        Assert.Equal(Modality.LiveMusic, parsed);
        Assert.Contains(Modality.LiveMusic, Modalities.All);
    }
}
