using System.Runtime.InteropServices;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>Borrowed file ranges remain readable after Linux page advice or Windows idle working-set trimming.</summary>
public sealed unsafe partial class MappedFilePagesTests : IDisposable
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

    [Fact]
    public void ReshapedExpertRowsKeepOnlyTheirOwnFileRanges()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        using Tensor stack = View(handle, 64, 5 * 4096);
        using Tensor rows = stack.Reshape(new TensorShape(10, 2048));
        using Tensor gate = rows.SliceRows(1, 2);
        using Tensor up = rows.SliceRows(3, 2);
        using Tensor down = rows.SliceRows(7, 2);
        Assert.Equal([new MappedFileRange(handle, 2112, 8192), new MappedFileRange(handle, 14400, 4096)],
            MappedFilePages.Of([up, down, gate]));
    }

    [Fact]
    public void IdleTrimRequiresResidentReadOnlyFilePagesWithoutLocks()
    {
        const uint valid = 1, oneUser = 2, readOnly = 2 << 4, shareable = 1 << 15;
        const uint ordinary = valid | oneUser | readOnly | shareable;
        Assert.True(MmapHandle.CanTrimIdlePage(ordinary));
        Assert.False(MmapHandle.CanTrimIdlePage(ordinary & ~valid));
        Assert.True(MmapHandle.CanTrimIdlePage(ordinary | (7u << 1)));
        Assert.False(MmapHandle.CanTrimIdlePage(ordinary & ~shareable));
        Assert.False(MmapHandle.CanTrimIdlePage(valid | oneUser | shareable | (4 << 4)));
        Assert.False(MmapHandle.CanTrimIdlePage(ordinary | (1u << 22))); // Locked
        Assert.False(MmapHandle.CanTrimIdlePage(ordinary | (1u << 23))); // LargePage
        Assert.False(MmapHandle.CanTrimIdlePage(ordinary | (1u << 31))); // Bad
    }

    [Fact]
    public void IdleTrimRejectsPartialOversizedAndDisposedRanges()
    {
        using MmapHandle mapping = MmapHandle.OpenRead(_path);
        Assert.False(mapping.TryTrimIdlePages(1, 1, out _));
        Assert.False(mapping.TryTrimIdlePages(0, MmapHandle.IdlePageBatch + 1, out _));
        Assert.False(mapping.TryTrimIdlePages(0, FileBytes / Environment.SystemPageSize + 1, out _));
        mapping.Dispose();
        Assert.False(mapping.TryTrimIdlePages(0, 1, out long exited));
        Assert.Equal(0, exited);
    }

    [Fact]
    public void WindowsIdleTrimLeavesALockedPageAloneAndTheFileReadable()
    {
        if (!OperatingSystem.IsWindows()) return;
        using MmapHandle mapping = MmapHandle.OpenRead(_path);
        int page = Environment.SystemPageSize;
        nint middle = (nint)mapping.PointerAt(2 * page);
        Assert.NotEqual(0, VirtualLock(middle, (nuint)page));
        try
        {
            Assert.Equal(_bytes, new ReadOnlySpan<byte>(mapping.BasePointer, FileBytes).ToArray());
            Assert.True(mapping.TryTrimIdlePages(page, 3, out long exited));
            Assert.InRange(exited, (long)page, 2L * page);
            Assert.Equal(_bytes, new ReadOnlySpan<byte>(mapping.BasePointer, FileBytes).ToArray());
        }
        finally
        {
            Assert.NotEqual(0, VirtualUnlock(middle, (nuint)page));
        }
    }

    [LibraryImport("kernel32.dll")]
    private static partial int VirtualLock(nint address, nuint length);

    [LibraryImport("kernel32.dll")]
    private static partial int VirtualUnlock(nint address, nuint length);

    public void Dispose() => File.Delete(_path);

    private static Tensor View(MmapHandle handle, long offset, int bytes)
    {
        Tensor t = new(handle.PointerAt(offset), new TensorShape(bytes), DType.U8);
        t.SetKeepAlive(handle);
        return t;
    }
}
