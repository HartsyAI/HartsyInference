using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>A delayed CPU copy checks a mapped expert's bytes only when the slot becomes reusable.</summary>
public sealed unsafe class CudaMappedExpertStagingTests : IDisposable
{
    private const int ComputeStream = 7, ExpertCount = 8, ExpertBytes = 2 * 34;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"mapped-experts-{Guid.NewGuid():N}.bin");
    private readonly byte[] _bytes = new byte[ExpertCount * ExpertBytes];
    private readonly MmapHandle _mapping;
    private readonly Tensor _bank, _flat;
    private readonly GpuTransferHelper.State _state = new() { StreamHandle = ComputeStream };
    private readonly DelayedDriver _driver = new();

    public CudaMappedExpertStagingTests()
    {
        new Random(149).NextBytes(_bytes);
        File.WriteAllBytes(_path, _bytes);
        _mapping = MmapHandle.OpenRead(_path);
        _bank = new Tensor(_mapping.BasePointer, new TensorShape(ExpertCount, 2, 32), DType.Q8_0);
        _bank.SetKeepAlive(_mapping);
        _flat = _bank.Reshape(new TensorShape(ExpertCount * 2, 32));
    }

    [Fact]
    public void Reuse_WaitsOnlyOnWrap_AndDrainsRemainingCopiesBeforeFree()
    {
        CudaMappedExpertStaging scope = Begin();
        for (int i = 0; i < ExpertCount; i++)
        {
            Assert.True(Upload(scope, i));
            Assert.Equal(Math.Max(i + 1 - 3, 0), _driver.Waits);
        }
        Assert.Equal(3 * ExpertBytes, _driver.AllocatedBytes);
        Assert.Equal(3, _driver.CreatedFences);
        Assert.Equal(0, _driver.Drains);
        scope.Dispose();
        scope.Dispose();

        Assert.Null(_state.ExpertStaging);
        Assert.Equal(1, _driver.Drains);
        Assert.Equal(1, _driver.Frees);
        Assert.Equal(3, _driver.DestroyedFences);
        for (int i = 0; i < ExpertCount; i++)
            Assert.Equal(_bytes.AsSpan(i * ExpertBytes, ExpertBytes).ToArray(), _driver.Completed[i]);
    }

    [Fact]
    public void OptIn_RequiresExactBankAndComputeStream_SkipsUnrelatedViewsWithoutAllocating()
    {
        using Tensor owned = new(_bank.Shape, _bank.DType);
        Assert.Null(CudaMappedExpertStaging.TryBegin(_state, [owned], _driver));
        CudaMappedExpertStaging scope = Begin();
        Assert.Null(CudaMappedExpertStaging.TryBegin(_state, [_bank], _driver));
        using Tensor other = new(_mapping.BasePointer, new TensorShape(2, 32), DType.Q8_0);
        other.SetKeepAlive(_mapping);
        Assert.False(scope.TryUpload(1, other, ExpertBytes, ComputeStream));
        using Tensor first = _flat.SliceRows(0, 2);
        Assert.False(scope.TryUpload(1, first, ExpertBytes, ComputeStream + 1));
        Assert.False(scope.TryUpload(1, _flat, ExpertCount * ExpertBytes, ComputeStream));
        Assert.Equal(0, _driver.Allocations);
        scope.Dispose();
        using CudaMappedExpertStaging next = Begin();
        scope.Dispose();
        Assert.False(Upload(scope, 0));
        Assert.True(Upload(next, 1));
    }

    [Fact]
    public void PinnedAllocationRefusal_FallsBackOncePerScope()
    {
        _driver.RefuseAllocation = true;
        using (CudaMappedExpertStaging scope = Begin())
        {
            Assert.False(Upload(scope, 0));
            Assert.False(Upload(scope, 1));
        }
        Assert.Equal(1, _driver.Allocations);
        Assert.Equal(0, _driver.CreatedFences);
        Assert.Equal(0, _driver.Drains);
        Assert.Equal(0, _driver.Frees);
        _driver.RefuseAllocation = false;
        using CudaMappedExpertStaging retry = Begin();
        Assert.True(Upload(retry, 2));
    }

    [Fact]
    public void RecordAndDrainFailures_KeepUnfencedPagesUntilSuccessfulDrain()
    {
        CudaMappedExpertStaging scope = Begin();
        _driver.FailRecord = true;
        Assert.Throws<InvalidOperationException>(() => Upload(scope, 0));
        Assert.False(Upload(scope, 1));
        _driver.FailDrain = true;
        Assert.Throws<InvalidOperationException>(scope.Dispose);
        Assert.Same(scope, _state.ExpertStaging);
        Assert.Equal(0, _driver.Frees);
        Assert.Equal(0, _driver.DestroyedFences);
        _driver.FailDrain = false;
        scope.Dispose();
        Assert.Equal(_bytes[..ExpertBytes], _driver.Completed[0]);
        Assert.Equal(1, _driver.Frees);
        Assert.Equal(1, _driver.DestroyedFences);
    }

    [Fact]
    public void EventReleaseFailure_StillReleasesOtherEventsAndHostBlock()
    {
        CudaMappedExpertStaging scope = Begin();
        Assert.True(Upload(scope, 0));
        Assert.True(Upload(scope, 1));
        _driver.FailFirstDestroy = true;
        Assert.Throws<AggregateException>(scope.Dispose);
        scope.Dispose();
        Assert.Equal(2, _driver.DestroyedFences);
        Assert.Equal(1, _driver.Frees);
        Assert.Null(_state.ExpertStaging);
    }

    private CudaMappedExpertStaging Begin() =>
        Assert.IsType<CudaMappedExpertStaging>(CudaMappedExpertStaging.TryBegin(_state, [_bank], _driver));

    private bool Upload(CudaMappedExpertStaging scope, int expert)
    {
        using Tensor view = _flat.SliceRows(2 * expert, 2);
        return scope.TryUpload((ulong)expert, view, ExpertBytes, ComputeStream);
    }

    public void Dispose()
    {
        _driver.FailDrain = false;
        _state.ExpertStaging?.Dispose();
        _state.StreamHandle = 0;
        _state.Dispose();
        _flat.Dispose();
        _bank.Dispose();
        _mapping.Dispose();
        File.Delete(_path);
    }

    private sealed class DelayedDriver : CudaMappedExpertStaging.IDriver
    {
        private readonly Dictionary<nint, (nint Host, int Bytes, int Destination)> _pending = [];
        private byte[] _pinned = [];
        internal readonly Dictionary<int, byte[]> Completed = [];
        internal int Allocations, AllocatedBytes, Frees, CreatedFences, DestroyedFences, Waits, Drains;
        internal bool RefuseAllocation, FailRecord, FailDrain, FailFirstDestroy;

        public nint TryAllocate(int bytes)
        {
            Allocations++;
            if (RefuseAllocation) return 0;
            AllocatedBytes = bytes;
            _pinned = GC.AllocateUninitializedArray<byte>(bytes, pinned: true);
            fixed (byte* block = _pinned) return (nint)block;
        }

        public nint CreateFence() => ++CreatedFences;

        public void CopyAndRecord(ulong destination, nint host, nuint bytes, nint stream, nint fence)
        {
            Assert.Equal((nint)ComputeStream, stream);
            _pending.Add(fence, (host, (int)bytes, (int)destination));
            if (FailRecord) throw new InvalidOperationException("Event record failed.");
        }

        public void Wait(nint fence)
        {
            Waits++;
            Complete(fence);
        }

        public void Drain(nint stream)
        {
            Assert.Equal((nint)ComputeStream, stream);
            Drains++;
            if (FailDrain) throw new InvalidOperationException("Stream drain failed.");
            foreach (nint fence in _pending.Keys.ToArray()) Complete(fence);
        }

        private void Complete(nint fence)
        {
            (nint host, int bytes, int destination) = _pending[fence];
            Completed.Add(destination, new ReadOnlySpan<byte>((void*)host, bytes).ToArray());
            _pending.Remove(fence);
        }

        public void DestroyFence(nint fence)
        {
            Assert.Empty(_pending);
            DestroyedFences++;
            if (FailFirstDestroy && DestroyedFences == 1) throw new InvalidOperationException("Event release failed.");
        }

        public void Free(nint host)
        {
            Assert.Empty(_pending);
            fixed (byte* block = _pinned) Assert.Equal((nint)block, host);
            Frees++;
            _pinned = [];
        }
    }
}
