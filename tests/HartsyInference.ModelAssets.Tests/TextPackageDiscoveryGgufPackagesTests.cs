using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The single-directory GGUF probe returns model entry points only: no recursion, no mmproj package, no checkpoint package.</summary>
public sealed class TextPackageDiscoveryGgufPackagesTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "text-gguf-packages-" + Guid.NewGuid().ToString("N"));

    public TextPackageDiscoveryGgufPackagesTests() => Directory.CreateDirectory(_root);

    [Fact]
    public void DiscoverGgufPackages_ReturnsSingleFilesAndSplitEntryPoints_WithoutSidecarsOrNestedPackages()
    {
        File.WriteAllBytes(Path.Combine(_root, "model.gguf"), []);
        File.WriteAllBytes(Path.Combine(_root, "split-00001-of-00002.gguf"), []);
        File.WriteAllBytes(Path.Combine(_root, "split-00002-of-00002.gguf"), []);
        File.WriteAllBytes(Path.Combine(_root, "mmproj-model.gguf"), []);
        string nested = Path.Combine(_root, "nested");
        Directory.CreateDirectory(nested);
        File.WriteAllBytes(Path.Combine(nested, "nested.gguf"), []);

        IReadOnlyList<TextModelPackage> packages = TextPackageDiscovery.DiscoverGgufPackages(_root);

        Assert.Equal(2, packages.Count);
        Assert.Contains(packages, package => package.Format == TextPackageFormat.Gguf
            && package.EntryPath == Path.Combine(_root, "model.gguf"));
        Assert.Contains(packages, package => package.Format == TextPackageFormat.SplitGguf
            && package.EntryPath == Path.Combine(_root, "split-00001-of-00002.gguf"));
        Assert.DoesNotContain(packages, package => package.EntryPath.Contains("nested", StringComparison.Ordinal));
        Assert.DoesNotContain(packages, package => package.EntryPath.Contains("mmproj", StringComparison.Ordinal));
    }

    [Fact]
    public void DiscoverGgufPackages_DoesNotProbeCheckpointDirectories()
    {
        File.WriteAllText(Path.Combine(_root, "config.json"), """{"model_type":"test_model"}""");
        File.WriteAllBytes(Path.Combine(_root, "model.safetensors"), [0]);

        IReadOnlyList<TextModelPackage> packages = TextPackageDiscovery.DiscoverGgufPackages(_root);

        Assert.Empty(packages);
    }

    [Fact]
    public void DiscoverGgufPackages_MissingDirectory_ReturnsEmpty()
    {
        Assert.Empty(TextPackageDiscovery.DiscoverGgufPackages(Path.Combine(_root, "missing")));
    }

    public void Dispose()
    {
        if (Directory.Exists(_root))
            Directory.Delete(_root, recursive: true);
    }
}
