using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>A text model that loads from a folder is handed that folder, by the resolver and by the downloader's primary path, not the
/// weights file: the text service reads a file as a GGUF.</summary>
// The models root is process-global: this class shares the "ModelsRootKnob" collection with every other test that sets it.
[Collection("ModelsRootKnob")]
public sealed class UnlimitedSvgResolverTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"usvg-resolve-{Guid.NewGuid():N}");

    public UnlimitedSvgResolverTests()
    {
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void TheCatalogIdResolvesToTheFolderHoldingTheWeights()
    {
        CatalogEntry entry = ModelCatalog.Find("unlimited-svg")!;
        string weights = ModelDownloader.TargetPath(ModelDownloader.PrimaryAsset(entry)!);
        Directory.CreateDirectory(Path.GetDirectoryName(weights)!);
        File.WriteAllBytes(weights, []);

        ModelSpec spec = ModelResolver.Resolve("unlimited-svg", null, Modality.Text);

        // The folder name is matched without regard to case on a case-insensitive disk, so the resolver may spell it as it probed it.
        Assert.Equal(Path.GetDirectoryName(weights), spec.LocalPath, ignoreCase: true);
        Assert.True(Directory.Exists(spec.LocalPath));
        Assert.Equal(Path.GetDirectoryName(weights), ModelDownloader.PrimaryLocalPath(entry), ignoreCase: true);
    }

    [Fact]
    public void ATextModelThatReadsAFileKeepsTheFile()
    {
        CatalogEntry entry = new() { Id = "x-file", DisplayName = "x", Architecture = "x", Status = ModelStatus.ValidationPending, Modality = Modality.Text, Assets = [new() { Repo = "a/b", RepoPath = "m.gguf", TargetSubdir = "LLM", Role = "transformer" }] };

        Assert.EndsWith("m.gguf", ModelDownloader.PrimaryLocalPath(entry), StringComparison.Ordinal);
    }

    [Fact]
    public void AFolderModelOfAnotherModalityKeepsItsPrimaryFile()
    {
        CatalogEntry entry = new()
        {
            Id = "x-video", DisplayName = "x", Architecture = "x", Status = ModelStatus.ValidationPending, Modality = Modality.Video, LoadsFromFolder = true,
            Assets = [new() { Repo = "a/b", RepoPath = "m.safetensors", TargetSubdir = "Video", Role = "transformer" }],
        };

        Assert.EndsWith("m.safetensors", ModelDownloader.PrimaryLocalPath(entry), StringComparison.Ordinal);
    }
}
