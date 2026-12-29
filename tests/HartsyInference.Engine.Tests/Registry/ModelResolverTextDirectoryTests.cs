using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>Text model directories resolve to the checkpoint file or folder the loader accepts, while other modalities keep directory paths unchanged.</summary>
public sealed class ModelResolverTextDirectoryTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-resolver-text-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root))
            Directory.Delete(_root, recursive: true);
    }

    private string NewDirectory(string name)
    {
        string directory = Path.Combine(_root, name);
        Directory.CreateDirectory(directory);
        return directory;
    }

    private string WriteGguf(string directory, string name)
    {
        string path = Path.Combine(directory, name);
        File.WriteAllText(path, string.Empty);
        return path;
    }

    private string WriteHfCheckpoint(string directory)
    {
        File.WriteAllText(Path.Combine(directory, "config.json"), """{"model_type":"test_model"}""");
        File.WriteAllBytes(Path.Combine(directory, "model.safetensors"), [0]);
        return directory;
    }

    [Fact]
    public void Qwen35ListingAndLookupSelectOneTextCheckpointWithItsVisionSidecar()
    {
        CatalogEntry entry = Assert.Single(ModelCatalog.ForModality(Modality.Text),
            row => string.Equals(row.Id, "qwen35", StringComparison.OrdinalIgnoreCase));
        Assert.Same(entry, ModelCatalog.Find("QWEN35"));
        Assert.True(entry.CliDrivable);
        Assert.Equal(ModelStatus.Verified, entry.Status);
        ModelAsset transformer = Assert.Single(entry.Assets, asset => asset.Role == "transformer");
        ModelAsset projection = Assert.Single(entry.Assets, asset => asset.Role == "mmproj");
        Assert.Same(transformer, ModelDownloader.PrimaryAsset(entry));
        Assert.Equal("Qwen3.5-0.8B-Q4_K_M.gguf", transformer.FileName);
        Assert.Equal("mmproj-F16.gguf", projection.FileName);
        Assert.Equal(transformer.TargetSubdir, projection.TargetSubdir);

        string directory = NewDirectory("qwen35");
        string gguf = WriteGguf(directory, transformer.FileName);
        WriteGguf(directory, projection.FileName);
        ModelSpec spec = ModelResolver.Resolve("QwEn35", directory, Modality.Text);
        Assert.Same(entry, spec.Catalog);
        Assert.Equal(Path.GetFullPath(gguf), spec.LocalPath);
    }

    [Fact]
    public void TextModelArgumentDirectoryWithOneGguf_ResolvesToTheFile()
    {
        string directory = NewDirectory("one-gguf");
        string gguf = WriteGguf(directory, "Qwen-Test-Q4_K_M.gguf");

        ModelSpec spec = ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text);

        Assert.Equal(Path.GetFullPath(gguf), spec.LocalPath);
    }

    [Fact]
    public void TextModelPathDirectoryWithOneGguf_ResolvesToTheFile()
    {
        string directory = NewDirectory("model-path-gguf");
        string gguf = WriteGguf(directory, "model-Q4_K_M.gguf");

        ModelSpec spec = ModelResolver.Resolve("unused-model", directory, Modality.Text);

        Assert.Equal(Path.GetFullPath(gguf), spec.LocalPath);
    }

    [Fact]
    public void TextModelArgumentFile_ResolvesUnchanged()
    {
        string directory = NewDirectory("direct-file");
        string gguf = WriteGguf(directory, "model.gguf");

        ModelSpec spec = ModelResolver.Resolve(gguf, modelPathArg: null, Modality.Text);

        Assert.Equal(Path.GetFullPath(gguf), spec.LocalPath);
    }

    [Fact]
    public void TextModelPathFile_ResolvesUnchanged()
    {
        string directory = NewDirectory("model-path-file");
        string gguf = WriteGguf(directory, "model.gguf");

        ModelSpec spec = ModelResolver.Resolve("unused-model", gguf, Modality.Text);

        Assert.Equal(Path.GetFullPath(gguf), spec.LocalPath);
    }

    [Fact]
    public void TextHfCheckpointDirectory_ResolvesToTheDirectory()
    {
        string directory = WriteHfCheckpoint(NewDirectory("hf-checkpoint"));

        ModelSpec spec = ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text);

        Assert.Equal(Path.GetFullPath(directory), spec.LocalPath);
    }

    [Fact]
    public void TextHfCheckpointWithMmprojSidecar_ResolvesToTheDirectory()
    {
        string directory = WriteHfCheckpoint(NewDirectory("hf-checkpoint-mmproj"));
        WriteGguf(directory, "mmproj-F16.gguf");

        ModelSpec spec = ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text);

        Assert.Equal(Path.GetFullPath(directory), spec.LocalPath);
    }

    [Fact]
    public void TextDirectoryWithModelAndMmproj_ResolvesToTheModel()
    {
        string directory = NewDirectory("model-and-mmproj");
        string model = WriteGguf(directory, "model.gguf");
        WriteGguf(directory, "model-mmproj.gguf");

        ModelSpec spec = ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text);

        Assert.Equal(Path.GetFullPath(model), spec.LocalPath);
    }

    [Fact]
    public void TextSplitGgufDirectory_ResolvesToTheFirstPart()
    {
        string directory = NewDirectory("split-gguf");
        string first = WriteGguf(directory, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
        WriteGguf(directory, "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
        WriteGguf(directory, "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
        WriteGguf(directory, "mmproj-Qwen4-35B-A3B-Q8_0.gguf");

        ModelSpec spec = ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text);

        Assert.Equal(Path.GetFullPath(first), spec.LocalPath);
    }

    [Fact]
    public void TextDirectoryWithMultipleGgufs_ThrowsAnAmbiguityError()
    {
        string directory = NewDirectory("multiple-ggufs");
        WriteGguf(directory, "model-Q4_K_M.gguf");
        WriteGguf(directory, "model-Q8_0.gguf");

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text));

        Assert.Contains("multiple GGUF files", error.Message, StringComparison.Ordinal);
        Assert.Contains("model-Q4_K_M.gguf", error.Message, StringComparison.Ordinal);
        Assert.Contains("model-Q8_0.gguf", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ModelsRootDiscovery_LeavesMultipleGgufsUnresolvedForCatalogFallback()
    {
        string directory = NewDirectory("root-multiple-ggufs");
        WriteGguf(directory, "model-Q4_K_M.gguf");
        WriteGguf(directory, "model-Q8_0.gguf");

        Assert.Null(ModelResolver.ResolveTextDirectory(directory));
    }

    [Fact]
    public void TextDirectoryWithoutGgufOrCheckpoint_ThrowsAResolutionError()
    {
        string directory = NewDirectory("empty");

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text));

        Assert.Contains("Could not resolve text model directory", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TextDirectoryWithCheckpointAndGguf_ThrowsAnAmbiguityError()
    {
        string directory = WriteHfCheckpoint(NewDirectory("checkpoint-and-gguf"));
        WriteGguf(directory, "model.gguf");

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => ModelResolver.Resolve(directory, modelPathArg: null, Modality.Text));

        Assert.Contains("safetensors checkpoint", error.Message, StringComparison.Ordinal);
        Assert.Contains(".gguf", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void NonTextDirectory_StillResolvesToTheDirectory()
    {
        string directory = NewDirectory("image-directory");

        ModelSpec spec = ModelResolver.Resolve(directory, modelPathArg: null, Modality.Image);

        Assert.Equal(Path.GetFullPath(directory), spec.LocalPath);
    }
}
