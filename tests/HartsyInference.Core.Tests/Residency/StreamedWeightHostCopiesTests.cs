using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

public sealed unsafe class StreamedWeightHostCopiesTests : IDisposable
{
    private const long FileBytes = 2500;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"streamed-host-copies-{Guid.NewGuid():N}.bin");
    private readonly byte[] _expected = new byte[FileBytes];

    public StreamedWeightHostCopiesTests()
    {
        new Random(11).NextBytes(_expected);
        File.WriteAllBytes(_path, _expected);
    }

    public void Dispose()
    {
        File.Delete(_path);
    }

    [Fact]
    public void TryGetOrCreate_MappedWeight_CopyEqualsFileBytes()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes);

        Assert.True(copies.TryGetOrCreate(weight, out nint host, out _));

        Assert.Equal(_expected, new ReadOnlySpan<byte>((void*)host, (int)FileBytes).ToArray());
    }

    [Fact]
    public void TryGetOrCreate_RegisteredMappedWeight_ReadsThroughTheFile()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        TensorFileExtents.Register(weight, handle, 0);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes);

        Assert.True(copies.TryGetOrCreate(weight, out nint host, out _));

        Assert.Equal(_expected, new ReadOnlySpan<byte>((void*)host, (int)FileBytes).ToArray());
    }

    [Fact]
    public void TryGetOrCreate_SameWeightTwice_ReturnsTheSameCopy()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes);

        Assert.True(copies.TryGetOrCreate(weight, out nint first, out _));
        Assert.True(copies.TryGetOrCreate(weight, out nint second, out _));

        Assert.Equal(first, second);
        Assert.Equal(1, copies.Count);
        Assert.Equal(FileBytes, copies.BytesHeld);
    }

    [Fact]
    public void TryGetOrCreate_OwnedTensor_IsRefusedAndNothingIsHeld()
    {
        using Tensor owned = new(new TensorShape(FileBytes), DType.U8);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes);

        Assert.False(copies.TryGetOrCreate(owned, out nint host, out _));

        Assert.Equal(0, host);
        Assert.Equal(0, copies.Count);
        Assert.Equal(0, copies.BytesHeld);
    }

    [Fact]
    public void TryGetOrCreate_CopyLargerThanCap_IsRefused()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes - 1);

        Assert.False(copies.TryGetOrCreate(weight, out _, out _));

        Assert.Equal(0, copies.Count);
        Assert.Equal(0, copies.BytesHeld);
    }

    [Fact]
    public void TryGetOrCreate_SecondCopyBeyondCap_IsRefusedAndFirstStays()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor first = MappedTensor(handle, FileBytes);
        Tensor second = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes + FileBytes / 2);

        Assert.True(copies.TryGetOrCreate(first, out _, out _));
        Assert.False(copies.TryGetOrCreate(second, out _, out _));

        Assert.Equal(1, copies.Count);
        Assert.Equal(FileBytes, copies.BytesHeld);
    }

    [Fact]
    public void Clear_FreesTheCopies_AndALaterRequestCopiesAgain()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes);
        Assert.True(copies.TryGetOrCreate(weight, out _, out _));

        copies.Clear();

        Assert.Equal(0, copies.Count);
        Assert.Equal(0, copies.BytesHeld);
        Assert.True(copies.TryGetOrCreate(weight, out nint host, out _));
        Assert.Equal(_expected, new ReadOnlySpan<byte>((void*)host, (int)FileBytes).ToArray());
    }

    [Fact]
    public void ZeroCap_RefusesEveryMappedWeight()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: 0);

        Assert.False(copies.TryGetOrCreate(weight, out _, out _));
    }

    [Fact]
    public void Dispose_IsIdempotent_AndRefusesLaterRequests()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        StreamedWeightHostCopies copies = new(capBytes: FileBytes);
        Assert.True(copies.TryGetOrCreate(weight, out _, out _));

        copies.Dispose();
        copies.Dispose();

        Assert.Throws<ObjectDisposedException>(() => copies.TryGetOrCreate(weight, out _, out _));
    }

    [Fact]
    public void NegativeCap_IsRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new StreamedWeightHostCopies(capBytes: -1));
    }

    [Fact]
    public void PinnedAllocator_CopyIsPinned_AndClearFreesItThroughTheSameAllocator()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        List<nint> pinnedFreed = [];
        using StreamedWeightHostCopies copies = new(FileBytes, PinnedAllocate, block =>
        {
            pinnedFreed.Add(block);
            NativeMemory.AlignedFree((void*)block);
        });

        Assert.True(copies.TryGetOrCreate(weight, out nint host, out bool pinned));

        Assert.True(pinned);
        Assert.Equal(_expected, new ReadOnlySpan<byte>((void*)host, (int)FileBytes).ToArray());
        copies.Clear();
        Assert.Equal(new[] { host }, pinnedFreed);
    }

    [Fact]
    public void PinnedAllocator_Refusal_FallsBackToNativeMemory()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        List<nint> pinnedFreed = [];
        using StreamedWeightHostCopies copies = new(FileBytes, _ => 0, block => pinnedFreed.Add(block));

        Assert.True(copies.TryGetOrCreate(weight, out nint host, out bool pinned));

        Assert.False(pinned);
        Assert.Equal(_expected, new ReadOnlySpan<byte>((void*)host, (int)FileBytes).ToArray());
        copies.Clear();
        Assert.Empty(pinnedFreed);
    }

    [Fact]
    public void Constructor_PinnedDelegatesMustComeAsAPair()
    {
        Assert.Throws<ArgumentException>(() => new StreamedWeightHostCopies(FileBytes, _ => 0, null));
    }

    private static nint PinnedAllocate(long bytes) => (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);

    [Fact]
    public void ReleaseUnmapped_FreesOnlyTheCopiesWhoseMappingClosed()
    {
        string otherPath = _path + ".other";
        File.WriteAllBytes(otherPath, _expected);
        try
        {
            MmapHandle closing = MmapHandle.OpenRead(_path);
            using MmapHandle open = MmapHandle.OpenRead(otherPath);
            Tensor unloaded = MappedTensor(closing, FileBytes);
            Tensor loaded = MappedTensor(open, FileBytes);
            using StreamedWeightHostCopies copies = new(capBytes: 2 * FileBytes);
            Assert.True(copies.TryGetOrCreate(unloaded, out _, out _));
            Assert.True(copies.TryGetOrCreate(loaded, out nint kept, out _));

            Assert.Equal(0, copies.ReleaseUnmapped());
            closing.Dispose();
            Assert.True(closing.IsDisposed);

            Assert.Equal(FileBytes, copies.ReleaseUnmapped());
            Assert.False(copies.Holds(unloaded));
            Assert.True(copies.Holds(loaded));
            Assert.Equal(FileBytes, copies.BytesHeld);
            Assert.Equal(_expected, new ReadOnlySpan<byte>((void*)kept, (int)FileBytes).ToArray());
        }
        finally
        {
            File.Delete(otherPath);
        }
    }

    [Fact]
    public void Holds_IsTrueOnlyOnceACopyExists()
    {
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = MappedTensor(handle, FileBytes);
        using StreamedWeightHostCopies copies = new(capBytes: FileBytes);

        Assert.False(copies.Holds(weight));
        Assert.True(copies.TryGetOrCreate(weight, out _, out _));
        Assert.True(copies.Holds(weight));
    }

    private static Tensor MappedTensor(MmapHandle handle, long byteCount)
    {
        Tensor tensor = new(handle.PointerAt(0), new TensorShape(byteCount), DType.U8);
        tensor.SetKeepAlive(handle);
        return tensor;
    }
}
