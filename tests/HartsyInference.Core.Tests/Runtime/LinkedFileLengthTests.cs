using HartsyInference.Core.Runtime;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Runtime;

/// <summary>Weight files are sized after their links (the box's MovieRoll DiT link reported 83 bytes for a 33,291,800,480-byte file). Each path
/// segment is resolved in turn, so a relative link under a linked folder (a Hugging Face snapshot's <c>../../blobs/&lt;sha&gt;</c>) lands where the
/// kernel opens it. The stand-in tests supply the link reader, so they run where links cannot be created.</summary>
public sealed class LinkedFileLengthTests : IDisposable
{
    private readonly string _root = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "linked-length-" + Guid.NewGuid().ToString("N")));

    public LinkedFileLengthTests() => Directory.CreateDirectory(_root);

    [Fact]
    public void ARelativeLinkUnderALinkedFolder_ResolvesAgainstTheRealFolder_ThroughTheStandIn()
    {
        // models/qwen -> <cache>/snapshots/rev, and snapshots/rev/shard -> ../../blobs/sha, as a Hugging Face cache links them.
        string blobs = Directory.CreateDirectory(Path.Combine(_root, "cache", "models--x", "blobs")).FullName;
        string snapshot = Directory.CreateDirectory(Path.Combine(_root, "cache", "models--x", "snapshots", "rev")).FullName;
        Write(Path.Combine(blobs, "sha"), 4096);
        Directory.CreateDirectory(Path.Combine(_root, "models"));
        string linkedFolder = Path.Combine(_root, "models", "qwen");
        Dictionary<string, string> links = new(StringComparer.OrdinalIgnoreCase)
        {
            [linkedFolder] = snapshot,
            [Path.Combine(snapshot, "shard")] = Path.Combine("..", "..", "blobs", "sha"),
        };
        string shard = Path.Combine(linkedFolder, "shard");

        // Joining the relative target to the path as written leaves the cache: that file does not exist.
        Assert.False(File.Exists(Path.GetFullPath(Path.Combine(linkedFolder, "..", "..", "blobs", "sha"))));
        Assert.Equal(4096, LinkedFileLength.Of(shard, links.GetValueOrDefault));
        Assert.Equal(4096, LinkedFileLength.OrZero(shard, links.GetValueOrDefault));
    }

    [Fact]
    public void ABrokenLink_IsMissing_ThroughTheStandIn()
    {
        string link = Path.Combine(_root, "link");
        Dictionary<string, string> links = new(StringComparer.OrdinalIgnoreCase) { [link] = Path.Combine(_root, "gone") };

        Assert.Throws<FileNotFoundException>(() => LinkedFileLength.Of(link, links.GetValueOrDefault));
        Assert.Equal(0, LinkedFileLength.OrZero(link, links.GetValueOrDefault));
    }

    [Fact]
    public void ALinkLoop_Throws_AndOrZeroIsZero_ThroughTheStandIn()
    {
        string a = Path.Combine(_root, "a"), b = Path.Combine(_root, "b");
        Dictionary<string, string> links = new(StringComparer.OrdinalIgnoreCase) { [a] = b, [b] = a };

        IOException loop = Assert.Throws<IOException>(() => LinkedFileLength.Of(a, links.GetValueOrDefault));
        Assert.Contains("Too many levels of symbolic links", loop.Message);
        Assert.Equal(0, LinkedFileLength.OrZero(a, links.GetValueOrDefault));
    }

    [Fact]
    public void APlainFile_IsItsOwnLength_AndAMissingOneThrowsOrIsZero()
    {
        string plain = Path.Combine(_root, "plain");
        Write(plain, 1234);
        Assert.Equal(1234, LinkedFileLength.Of(plain));
        string missing = Path.Combine(_root, "missing");
        Assert.Throws<FileNotFoundException>(() => LinkedFileLength.Of(missing));
        Assert.Equal(0, LinkedFileLength.OrZero(missing));
    }

    [SymbolicLinkFact]
    public void ARealLink_IsSizedByItsTarget_AndABrokenOneIsMissing()
    {
        string target = Path.Combine(_root, "target");
        Write(target, 4096);
        string link = Path.Combine(_root, "link");
        File.CreateSymbolicLink(link, target);

        Assert.NotEqual(4096, new FileInfo(link).Length);
        Assert.Equal(4096, LinkedFileLength.Of(link));
        Assert.Equal(4096, LinkedFileLength.OrZero(link));

        File.Delete(target);
        Assert.Throws<FileNotFoundException>(() => LinkedFileLength.Of(link));
        Assert.Equal(0, LinkedFileLength.OrZero(link));
    }

    [SymbolicLinkFact]
    public void ARealRelativeLinkUnderALinkedFolder_IsSizedByItsBlob()
    {
        string blobs = Directory.CreateDirectory(Path.Combine(_root, "cache", "models--x", "blobs")).FullName;
        string snapshot = Directory.CreateDirectory(Path.Combine(_root, "cache", "models--x", "snapshots", "rev")).FullName;
        Write(Path.Combine(blobs, "sha"), 4096);
        File.CreateSymbolicLink(Path.Combine(snapshot, "shard"), Path.Combine("..", "..", "blobs", "sha"));
        Directory.CreateDirectory(Path.Combine(_root, "models"));
        Directory.CreateSymbolicLink(Path.Combine(_root, "models", "qwen"), snapshot);

        Assert.Equal(4096, LinkedFileLength.Of(Path.Combine(_root, "models", "qwen", "shard")));
    }

    [Fact]
    public void AFileUnderAWindowsJunction_IsSizedAndCanonicalizedThroughIt()
    {
        // Junctions need no admin rights, so this runs the real link reader on Windows; the models drive uses them.
        if (!OperatingSystem.IsWindows()) return;
        string real = Directory.CreateDirectory(Path.Combine(_root, "real")).FullName;
        Write(Path.Combine(real, "weights.bin"), 2048);
        string junction = Path.Combine(_root, "junction");
        using (System.Diagnostics.Process mklink = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("cmd.exe", $"/c mklink /J \"{junction}\" \"{real}\"")
               { UseShellExecute = false, RedirectStandardOutput = true, CreateNoWindow = true })!)
        {
            mklink.WaitForExit();
            Assert.Equal(0, mklink.ExitCode);
        }

        try
        {
            Assert.Equal(2048, LinkedFileLength.Of(Path.Combine(junction, "weights.bin")));
            Assert.Equal(Path.Combine(real, "weights.bin"), FileSystemPathIdentity.Canonicalize(Path.Combine(junction, "weights.bin")), ignoreCase: true);
        }
        finally
        {
            // Removes the junction itself; a recursive delete of the folder holding it is refused.
            Directory.Delete(junction);
        }
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private static void Write(string path, int bytes) => File.WriteAllBytes(path, new byte[bytes]);
}
