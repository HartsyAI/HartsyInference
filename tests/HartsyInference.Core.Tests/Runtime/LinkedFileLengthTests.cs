using HartsyInference.Core.Runtime;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Runtime;

/// <summary>Weight files are sized after their links: a link reports its own length (the box's MovieRoll DiT link reported 83 bytes for a
/// 33,291,800,480-byte file), so the length comes from the target, and a link whose target is gone is a missing file.</summary>
public sealed class LinkedFileLengthTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "linked-length-" + Guid.NewGuid().ToString("N"));

    public LinkedFileLengthTests() => Directory.CreateDirectory(_directory);

    [Fact]
    public void ALinkIsSizedByItsTarget_ThroughTheResolutionSeam()
    {
        string link = Write("link", 83);
        FileInfo target = new(Write("target", 4096));

        Assert.Equal(4096, LinkedFileLength.Of(link, info => info.FullName == link ? target : info));
        Assert.Equal(4096, LinkedFileLength.OrZero(link, info => info.FullName == link ? target : info));
    }

    [Fact]
    public void ABrokenLink_IsMissing_ThroughTheResolutionSeam()
    {
        string link = Write("link", 83);

        Assert.Throws<FileNotFoundException>(() => LinkedFileLength.Of(link, _ => null));
        Assert.Equal(0, LinkedFileLength.OrZero(link, _ => null));
    }

    [Fact]
    public void APlainFile_IsItsOwnLength_AndAMissingOneThrowsOrIsZero()
    {
        Assert.Equal(1234, LinkedFileLength.Of(Write("plain", 1234)));
        string missing = Path.Combine(_directory, "missing");
        Assert.Throws<FileNotFoundException>(() => LinkedFileLength.Of(missing));
        Assert.Equal(0, LinkedFileLength.OrZero(missing));
    }

    [SymbolicLinkFact]
    public void ARealLink_IsSizedByItsTarget_AndABrokenOneIsMissing()
    {
        string target = Write("target", 4096);
        string link = Path.Combine(_directory, "link");
        File.CreateSymbolicLink(link, target);

        Assert.NotEqual(4096, new FileInfo(link).Length);
        Assert.Equal(4096, LinkedFileLength.Of(link));
        Assert.Equal(4096, LinkedFileLength.OrZero(link));

        File.Delete(target);
        Assert.Throws<FileNotFoundException>(() => LinkedFileLength.Of(link));
        Assert.Equal(0, LinkedFileLength.OrZero(link));
    }

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private string Write(string name, int bytes)
    {
        string path = Path.Combine(_directory, name);
        File.WriteAllBytes(path, new byte[bytes]);
        return path;
    }
}
