using System.Security.Cryptography;
using HartsyInference.Audio.Cache;
using HartsyInference.Core.Exceptions;
using Xunit;

namespace HartsyInference.Audio.Tests.Cache;

/// <summary>A file that already passed its pinned hash is not hashed again until its size, time, path or pin changes.</summary>
public sealed class VerifiedHashMemoTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("hash-memo-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Memo => Path.Combine(_dir, ".memo.json");

    private string Write(string name, byte[] bytes)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

    private static Action<string, string> Counting(Action onCall) => (path, expected) =>
    {
        onCall();
        AudioModelCache.VerifySha256(path, expected);
    };

    [Fact]
    public void ThePassedFileIsNotHashedAgain_UntilItChanges()
    {
        byte[] bytes = [1, 2, 3, 4, 5, 6, 7, 8];
        string path = Write("a.bin", bytes);
        int calls = 0;

        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.True(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.True(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes).ToLowerInvariant(), Counting(() => calls++)));
        Assert.Equal(1, calls);

        // Same size, different time: hashed again.
        File.SetLastWriteTimeUtc(path, File.GetLastWriteTimeUtc(path).AddMinutes(5));
        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.Equal(2, calls);
        Assert.True(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.Equal(2, calls);
    }

    [Fact]
    public void ATruncatedOrReplacedFileIsHashedAgain_AndRefusedWhenItFailsThePin()
    {
        byte[] bytes = [9, 8, 7, 6, 5, 4, 3, 2];
        string path = Write("b.bin", bytes);
        VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), AudioModelCache.VerifySha256);

        File.WriteAllBytes(path, bytes[..4]);

        Assert.Throws<HartsyInferenceException>(() => VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), AudioModelCache.VerifySha256));
    }

    [Fact]
    public void AnotherPinOnTheSameFileIsHashedAgain_AndAFailedVerifyIsNotRemembered()
    {
        byte[] bytes = [1, 1, 2, 3, 5, 8, 13, 21];
        string path = Write("c.bin", bytes);
        int calls = 0;
        string wrong = Hash([0]);

        Assert.Throws<HartsyInferenceException>(() => VerifiedHashMemo.VerifyOrSkip(Memo, path, wrong, Counting(() => calls++)));
        Assert.Throws<HartsyInferenceException>(() => VerifiedHashMemo.VerifyOrSkip(Memo, path, wrong, Counting(() => calls++)));
        Assert.Equal(2, calls);

        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash([0, 1]), (_, _) => calls++));
        Assert.Equal(4, calls);
    }

    [Fact]
    public void AnUnreadableOrUnwritableMemoOnlyCostsTheHash()
    {
        byte[] bytes = [4, 4, 4, 4];
        string path = Write("d.bin", bytes);
        File.WriteAllText(Memo, "{ not json");
        int calls = 0;

        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.True(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.Equal(1, calls);

        // A memo path whose folder is a file cannot be written: still verified, nothing remembered.
        string blocked = Path.Combine(path, "memo.json");
        Assert.False(VerifiedHashMemo.VerifyOrSkip(blocked, path, Hash(bytes), Counting(() => calls++)));
        Assert.False(VerifiedHashMemo.VerifyOrSkip(blocked, path, Hash(bytes), Counting(() => calls++)));
        Assert.Equal(3, calls);
    }

    [Fact]
    public void AFreshDownloadIsHashedEvenWhenAnEntryMatchesItsSizeAndTime()
    {
        byte[] bytes = [3, 1, 4, 1, 5, 9, 2, 6];
        string path = Write("e.bin", bytes);
        VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), AudioModelCache.VerifySha256);
        int calls = 0;

        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++), alwaysVerify: true));
        Assert.Equal(1, calls);
        Assert.True(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));

        // Same size and time, other bytes: the entry matches the file, the pin does not, and a download is refused.
        File.WriteAllBytes(path, [2, 7, 1, 8, 2, 8, 1, 8]);
        File.SetLastWriteTimeUtc(path, File.GetLastWriteTimeUtc(path));
        Assert.Throws<HartsyInferenceException>(() => VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), AudioModelCache.VerifySha256, alwaysVerify: true));
    }

    [Theory]
    [InlineData("{\"PATH\": null}")]
    [InlineData("{\"PATH\": {\"Length\": 4, \"LastWriteTicks\": 1}}")]
    [InlineData("{\"PATH\": {\"Sha256\": null, \"Length\": 4, \"LastWriteTicks\": 1}}")]
    [InlineData("{\"PATH\": {\"Sha256\": \"x\", \"Length\": 4, \"LastWriteTicks\": 1}, \"path\": {\"Sha256\": \"y\", \"Length\": 4, \"LastWriteTicks\": 1}}")]
    [InlineData("[]")]
    [InlineData("{\"PATH\": 5}")]
    [InlineData("null")]
    public void ValidJsonThatIsNotOurMemoIsReadAsNoEntry(string memo)
    {
        byte[] bytes = [6, 6, 6, 6];
        string path = Write("f.bin", bytes);
        File.WriteAllText(Memo, memo.Replace("PATH", path.Replace("\\", "\\\\")));
        int calls = 0;

        Assert.False(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.True(VerifiedHashMemo.VerifyOrSkip(Memo, path, Hash(bytes), Counting(() => calls++)));
        Assert.Equal(1, calls);
    }
}
