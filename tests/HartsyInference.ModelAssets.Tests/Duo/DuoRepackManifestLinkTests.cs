using HartsyInference.ModelAssets.Duo;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Duo;

/// <summary>A merged Duo folder verifies its files by size after their links: a shard linked into place is the size of the file behind it.
/// The link reader is supplied, so this runs where links cannot be created.</summary>
public sealed class DuoRepackManifestLinkTests : IDisposable
{
    private readonly string _root = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "duo-manifest-links-" + Guid.NewGuid().ToString("N")));

    public DuoRepackManifestLinkTests() => Directory.CreateDirectory(_root);

    [Fact]
    public void ALinkedShard_VerifiesBySizeOfItsTarget_AndAChangedOrMissingOneIsNamed()
    {
        string folder = Directory.CreateDirectory(Path.Combine(_root, "merged")).FullName;
        string target = Path.Combine(_root, "elsewhere.safetensors");
        File.WriteAllBytes(target, new byte[4096]);
        // The entry the link occupies, with a link's own length.
        string shard = Path.Combine(folder, "model-00001-of-00001.safetensors");
        File.WriteAllBytes(shard, new byte[83]);
        DuoRepackFile[] files = [new("model-00001-of-00001.safetensors", 4096, "")];
        Dictionary<string, string> links = new(StringComparer.OrdinalIgnoreCase) { [shard] = target };

        Assert.Null(DuoRepackManifest.ChangedFile(folder, files, links.GetValueOrDefault));
        // Read as written, the entry is 83 bytes: the refusal the link used to cause.
        Assert.Equal(files[0], DuoRepackManifest.ChangedFile(folder, files));
        DuoRepackFile[] missing = [.. files, new("model-extra.safetensors", 10, "")];
        Assert.Equal(missing[1], DuoRepackManifest.ChangedFile(folder, missing, links.GetValueOrDefault));
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);
}
