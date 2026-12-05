using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>The file ranges of borrowed mapped tensors, and dropping their pages: merged per mapping, owned tensors skipped, the mapping still
/// reads the file's bytes afterwards (a real drop and re-fault on Linux), nothing dropped elsewhere.</summary>
public sealed unsafe class MappedFilePagesTests : IDisposable
{
    private const int FileBytes = 5 * 4096 + 777;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"mapped-pages-{Guid.NewGuid():N}.bin");
    private readonly byte[] _bytes = new byte[FileBytes];

    public MappedFilePagesTests()
    {
        new Random(5).NextBytes(_bytes);
        File.WriteAllBytes(_path, _bytes);
    }

    [Fact]
    public void Of_MergesTouchingViewsPerMapping_AndSkipsOwnedTensors()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor a = View(handle, 100, 1000), b = View(handle, 1100, 3000), c = View(handle, 9000, 500);
        Tensor viewOfB = new(handle.PointerAt(2000), new TensorShape(100), DType.U8);
        viewOfB.SetKeepAlive(b);
        using Tensor owned = new(new TensorShape(64), DType.U8);

        IReadOnlyList<MappedFileRange> ranges = MappedFilePages.Of([c, b, owned, a, viewOfB]);

        Assert.Equal([new MappedFileRange(handle, 100, 4000), new MappedFileRange(handle, 9000, 500)], ranges);
    }

    [Fact]
    public void Drop_KeepsTheMappingReadable_AndIsANoOpOffLinux()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor whole = View(handle, 0, FileBytes);
        Assert.Equal(_bytes, new ReadOnlySpan<byte>(handle.BasePointer, FileBytes).ToArray());   // faults every page in

        long dropped = MappedFilePages.Drop(MappedFilePages.Of([whole]));

        long page = Environment.SystemPageSize;
        Assert.Equal(OperatingSystem.IsLinux() ? FileBytes / page * page : 0, dropped);
        Assert.Equal(_bytes, new ReadOnlySpan<byte>(handle.BasePointer, FileBytes).ToArray());
    }

    [Fact]
    public void DropPages_ShrinksInwardToWholePages()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        long page = Environment.SystemPageSize;
        Assert.Equal(0, handle.DropPages(1, page));   // no whole page inside
        Assert.Equal(OperatingSystem.IsLinux() ? 2 * page : 0, handle.DropPages(page - 1, 3 * page));
        Assert.Throws<ArgumentOutOfRangeException>(() => handle.DropPages(0, FileBytes + 1));
    }

    public void Dispose() => File.Delete(_path);

    private static Tensor View(MmapHandle handle, long offset, int bytes)
    {
        Tensor t = new(handle.PointerAt(offset), new TensorShape(bytes), DType.U8);
        t.SetKeepAlive(handle);
        return t;
    }
}
