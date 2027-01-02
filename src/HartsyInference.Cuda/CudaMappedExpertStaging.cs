using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

/// <summary>Stages views of registered expert banks on the compute stream. The model owns the scope.</summary>
internal sealed class CudaMappedExpertStaging : IDisposable
{
    // A gate/up pair and a down projection can be queued while the host reads the next expert.
    private const int SlotCount = 3, MaxSlotBytes = 6 << 20;
    private readonly GpuTransferHelper.State _state;
    private readonly HashSet<Tensor> _banks;
    private readonly int _slotBytes;
    private readonly IDriver _driver;
    private readonly nint[] _fences = new nint[SlotCount];
    private nint _host;
    private int _slot;
    private bool _disabled;

    private CudaMappedExpertStaging(GpuTransferHelper.State state, HashSet<Tensor> banks, int slotBytes, IDriver driver)
    {
        _state = state;
        _banks = banks;
        _slotBytes = slotBytes;
        _driver = driver;
    }

    /// <summary>Registers only mapped quantized banks. A second model sharing the backend keeps ordinary staging.</summary>
    internal static CudaMappedExpertStaging? TryBegin(GpuTransferHelper.State state, IEnumerable<Tensor> banks, IDriver? driver = null)
    {
        HashSet<Tensor> eligible = new(ReferenceEqualityComparer.Instance);
        int slotBytes = 0;
        foreach (Tensor bank in banks)
        {
            if (bank.Shape.Rank != 3 || bank.Shape[0] <= 0 || !bank.DType.IsQuantized || !MappedTensorReads.IsMappedView(bank))
                continue;
            long bytes = bank.DType.ComputeByteCount(bank.ElementCount / bank.Shape[0]);
            if (bytes is <= 0 or > MaxSlotBytes) continue;
            slotBytes = Math.Max(slotBytes, (int)bytes);
            eligible.Add(bank);
        }
        if (slotBytes == 0) return null;
        lock (state.MappedStaging)
        {
            if (state.ExpertStaging is not null) return null;
            return state.ExpertStaging = new CudaMappedExpertStaging(state, eligible, slotBytes, driver ?? Driver.Instance);
        }
    }

    /// <summary>Called under the mapped staging lock after rejecting capture. False selects the ordinary blocking upload.</summary>
    internal unsafe bool TryUpload(ulong destination, Tensor source, nuint bytes, nint stream)
    {
        if (_disabled || stream == 0 || stream != _state.StreamHandle || bytes == 0 || bytes > (nuint)_slotBytes
            || source.Shape.Rank != 2 || !source.DType.IsQuantized || !BelongsToBank(source))
            return false;
        if (bytes > (nuint)source.DType.ComputeByteCount(source.ElementCount))
            throw new ArgumentOutOfRangeException(nameof(bytes));
        if (_host == 0)
        {
            _host = _driver.TryAllocate(SlotCount * _slotBytes);
            if (_host == 0)
            {
                _disabled = true;
                return false;
            }
        }

        ref nint fence = ref _fences[_slot];
        if (fence != 0) _driver.Wait(fence);
        nint slot = _host + _slot * _slotBytes;
        // The mapping is read synchronously. Only our page-locked copy is ever a DMA source.
        MappedTensorReads.Read(source, 0, (byte*)slot, (long)bytes);
        _state.Context?.EnsureCurrent();
        if (fence == 0) fence = _driver.CreateFence();
        try
        {
            _driver.CopyAndRecord(destination, slot, bytes, stream, fence);
        }
        catch
        {
            // A failed event record may have left an unfenced copy in flight. Never overwrite that slot.
            _disabled = true;
            throw;
        }
        _slot = (_slot + 1) % SlotCount;
        return true;
    }

    private bool BelongsToBank(Tensor view)
    {
        // Follow SliceRows / Reshape ownership, bounded like MappedTensorReads.FindMapping.
        for (int depth = 0; depth < 8 && view.KeepAliveOwner is Tensor parent; depth++)
        {
            if (_banks.Contains(parent)) return true;
            view = parent;
        }
        return false;
    }

    /// <summary>Drains even a partially submitted upload before releasing its pages. Backend teardown retries a failed drain.</summary>
    public void Dispose()
    {
        lock (_state.MappedStaging)
        {
            if (!ReferenceEquals(_state.ExpertStaging, this)) return;
            _disabled = true;
            if (_host != 0)
            {
                _state.Context?.EnsureCurrent();
                _driver.Drain(_state.RequireLiveStream("releasing mapped expert staging"));
            }
            _state.ExpertStaging = null;
            List<Exception>? failures = null;
            foreach (nint fence in _fences)
            {
                if (fence == 0) continue;
                try { _driver.DestroyFence(fence); }
                catch (Exception error) { (failures ??= []).Add(error); }
            }
            if (_host != 0)
            {
                try { _driver.Free(_host); }
                catch (Exception error) { (failures ??= []).Add(error); }
            }
            if (failures is not null) throw new AggregateException("Failed to release CUDA mapped expert staging.", failures);
        }
    }

    /// <summary>Driver operations separated so a CPU test can defer reading the host bytes until the fence.</summary>
    internal interface IDriver
    {
        nint TryAllocate(int bytes);
        nint CreateFence();
        void CopyAndRecord(ulong destination, nint host, nuint bytes, nint stream, nint fence);
        void Wait(nint fence);
        void Drain(nint stream);
        void DestroyFence(nint fence);
        void Free(nint host);
    }

    private sealed class Driver : IDriver
    {
        internal static readonly Driver Instance = new();

        public nint TryAllocate(int bytes) =>
            CudaDriverApi.cuMemHostAlloc(out nint host, (nuint)bytes, CudaDriverApi.CU_MEMHOSTALLOC_PORTABLE) == 0 ? host : 0;

        public nint CreateFence()
        {
            CudaDriverApi.cuEventCreate(out nint fence, CudaDriverApi.CU_EVENT_DISABLE_TIMING).ThrowOnError();
            return fence;
        }

        public void CopyAndRecord(ulong destination, nint host, nuint bytes, nint stream, nint fence)
        {
            CudaDriverApi.cuMemcpyHtoDAsync(destination, host, bytes, stream).ThrowOnError();
            CudaDriverApi.cuEventRecord(fence, stream).ThrowOnError();
        }

        public void Wait(nint fence) => CudaDriverApi.cuEventSynchronize(fence).ThrowOnError();
        public void Drain(nint stream) => CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
        public void DestroyFence(nint fence) => CudaDriverApi.cuEventDestroy(fence).ThrowOnError();
        public void Free(nint host) => CudaDriverApi.cuMemFreeHost(host).ThrowOnError();
    }
}
