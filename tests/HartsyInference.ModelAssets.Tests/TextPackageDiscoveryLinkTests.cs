using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The text package listing sizes files after their links and does not drop a directory over one dangling link.</summary>
public sealed class TextPackageDiscoveryLinkTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "text-packages-" + Guid.NewGuid().ToString("N"));

    public TextPackageDiscoveryLinkTests() => Directory.CreateDirectory(_root);

    [Fact]
    public void AGgufFile_IsListedWithItsLength()
    {
        File.WriteAllBytes(Path.Combine(_root, "good.gguf"), new byte[3000]);

        TextPackageScan scan = TextPackageDiscovery.Discover(_root);

        TextModelPackage package = Assert.Single(scan.Packages);
        Assert.Equal(3000, package.TotalBytes);
        Assert.Empty(scan.Problems);
    }

    [SymbolicLinkFact]
    public void ADanglingLink_IsListedAtZero_AndItsNeighbourKeepsItsSize()
    {
        File.WriteAllBytes(Path.Combine(_root, "good.gguf"), new byte[3000]);
        string gone = Path.Combine(_root, "gone.bin");
        File.WriteAllBytes(gone, new byte[10]);
        File.CreateSymbolicLink(Path.Combine(_root, "dangling.gguf"), gone);
        File.Delete(gone);

        TextPackageScan scan = TextPackageDiscovery.Discover(_root);

        Assert.Empty(scan.Problems);
        Assert.Equal(2, scan.Packages.Count);
        Assert.Equal(3000, scan.Packages.Single(p => p.Id.Contains("good", StringComparison.Ordinal)).TotalBytes);
        Assert.Equal(0, scan.Packages.Single(p => p.Id.Contains("dangling", StringComparison.Ordinal)).TotalBytes);
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);
}
