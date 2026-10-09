using HartsyInference.LLM.Tests.DeepSeekV41;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Quant;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>Discovery over a fixture tree, opening no weight: a checkpoint directory is one package whose shards are its parts; a GGUF file is one package; a complete
/// split is one package, and an incomplete one names its missing parts; an <c>mmproj</c> beside a lone model is that model's vision sidecar, and never a model of its own.</summary>
public sealed class TextPackageDiscoveryTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-discovery-" + Guid.NewGuid().ToString("N"));

    public TextPackageDiscoveryTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void Fixture_Tree_Yields_One_Package_Per_Model_With_Its_Parts_And_Sidecars()
    {
        TinyDeepSeekV41Checkpoint.Write(Directory.CreateDirectory(Path.Combine(_root, "hf-official")).FullName);
        TinyDeepSeekV41Checkpoint.Write(Directory.CreateDirectory(Path.Combine(_root, "hf-mlx")).FullName, QuantFlavor.Mlx);
        string llm = Directory.CreateDirectory(Path.Combine(_root, "llm")).FullName;
        for (int part = 1; part <= 3; part++)
            File.WriteAllBytes(Path.Combine(llm, $"qwen-{part:D5}-of-00003.gguf"), [1, 2, 3]);
        File.WriteAllBytes(Path.Combine(llm, "partial-00001-of-00002.gguf"), [1]);
        string vision = Directory.CreateDirectory(Path.Combine(llm, "vision")).FullName;
        File.WriteAllBytes(Path.Combine(vision, "single.gguf"), [1, 2, 3, 4]);
        File.WriteAllBytes(Path.Combine(vision, "mmproj-single.gguf"), [9]);
        string shared = Directory.CreateDirectory(Path.Combine(llm, "shared")).FullName;
        File.WriteAllBytes(Path.Combine(shared, "a.gguf"), [1]);
        File.WriteAllBytes(Path.Combine(shared, "b.gguf"), [1]);
        File.WriteAllBytes(Path.Combine(shared, "mmproj-shared.gguf"), [9]);
        string nested = Directory.CreateDirectory(Path.Combine(llm, "nested")).FullName;
        File.WriteAllBytes(Path.Combine(nested, "deep.gguf"), [1]);

        IReadOnlyList<TextModelPackage> packages = TextPackageDiscovery.Discover(_root);

        string[] expected = ["hf-mlx", "hf-official", "llm/nested/deep.gguf", "llm/partial", "llm/qwen", "llm/shared/a.gguf", "llm/shared/b.gguf", "llm/vision/single.gguf"];
        Assert.Equal(expected, packages.Select(p => p.Id).ToArray());
        Assert.DoesNotContain(packages, p => p.Id.Contains("mmproj", StringComparison.Ordinal));
    }

    [Fact]
    public void Checkpoint_Directories_Are_Packages_Whose_Shards_Are_Their_Parts()
    {
        TinyDeepSeekV41Checkpoint.Write(Directory.CreateDirectory(Path.Combine(_root, "hf-official")).FullName);
        TinyDeepSeekV41Checkpoint.Write(Directory.CreateDirectory(Path.Combine(_root, "hf-mlx")).FullName, QuantFlavor.Mlx);

        TextModelPackage official = Find(_root, "hf-official");
        Assert.Equal(TextPackageFormat.SafetensorsShards, official.Format);
        Assert.Equal("Official", official.Quant);
        Assert.Equal(["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"], official.Files);
        Assert.Empty(official.Problems);
        // The fixture writes its DSpark draft (mtp) tensors, and serving does not run them yet.
        Assert.Equal("DSpark speculation is not wired into serving yet", official.Speculation.Reason);
        Assert.False(official.Speculation.Supported);

        TextModelPackage mlx = Find(_root, "hf-mlx");
        Assert.Equal("Mlx", mlx.Quant);
        Assert.Equal("MLX checkpoints are not served with DSpark speculation", mlx.Speculation.Reason);
    }

    [Fact]
    public void Split_GGUF_Is_One_Package_And_Names_Its_Missing_Parts()
    {
        string llm = Directory.CreateDirectory(Path.Combine(_root, "llm")).FullName;
        for (int part = 1; part <= 3; part++)
            File.WriteAllBytes(Path.Combine(llm, $"qwen-{part:D5}-of-00003.gguf"), [1, 2, 3]);
        File.WriteAllBytes(Path.Combine(llm, "partial-00001-of-00002.gguf"), [1]);

        TextModelPackage split = Find(_root, "llm/qwen");
        Assert.Equal(TextPackageFormat.SplitGguf, split.Format);
        Assert.Equal(3, split.Files.Count);
        Assert.Equal("qwen-00001-of-00003.gguf", Path.GetFileName(split.EntryPath));
        Assert.Equal(9, split.TotalBytes);
        Assert.DoesNotContain(split.Problems, p => p.StartsWith("missing part", StringComparison.Ordinal));
        // The loader reads single files only, so a split is not loadable as it stands.
        Assert.Contains(split.Problems, p => p.Contains("merge the parts", StringComparison.Ordinal));

        TextModelPackage partial = Find(_root, "llm/partial");
        Assert.Equal(TextPackageFormat.SplitGguf, partial.Format);
        Assert.Contains("missing part(s) 2 of 2", partial.Problems);
    }

    [Fact]
    public void Lone_Model_Takes_The_Mmproj_Beside_It_As_Its_Vision_Sidecar()
    {
        string vision = Directory.CreateDirectory(Path.Combine(_root, "vision")).FullName;
        File.WriteAllBytes(Path.Combine(vision, "single.gguf"), [1, 2, 3, 4]);
        File.WriteAllBytes(Path.Combine(vision, "mmproj-single.gguf"), [9]);

        TextModelPackage single = Find(_root, "vision/single.gguf");
        Assert.Equal(TextPackageFormat.Gguf, single.Format);
        TextPackageSidecar sidecar = Assert.Single(single.Sidecars);
        Assert.Equal("vision", sidecar.Role);
        Assert.Equal("mmproj-single.gguf", Path.GetFileName(sidecar.Path));
        Assert.Equal("GGUF packages carry no DSpark draft head", single.Speculation.Reason);
        Assert.Empty(single.Problems);
    }

    [Fact]
    public void Several_Models_Sharing_A_Directory_Do_Not_Take_One_Mmproj()
    {
        string shared = Directory.CreateDirectory(Path.Combine(_root, "shared")).FullName;
        File.WriteAllBytes(Path.Combine(shared, "a.gguf"), [1]);
        File.WriteAllBytes(Path.Combine(shared, "b.gguf"), [1]);
        File.WriteAllBytes(Path.Combine(shared, "mmproj-shared.gguf"), [9]);

        TextModelPackage a = Find(_root, "shared/a.gguf");
        Assert.Empty(a.Sidecars);
        Assert.Contains(a.Problems, p => p.Contains("is not attached: 2 models share this directory", StringComparison.Ordinal));
        Assert.Empty(Find(_root, "shared/b.gguf").Sidecars);
    }

    [Fact]
    public void A_Missing_Root_Yields_No_Packages()
    {
        Assert.Empty(TextPackageDiscovery.Discover(Path.Combine(_root, "absent")));
    }

    private static TextModelPackage Find(string root, string id) =>
        TextPackageDiscovery.Discover(root).Single(p => p.Id == id);
}
