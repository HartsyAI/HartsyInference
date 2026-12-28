using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

/// <summary>CUDA's <see cref="IHostRowTransfer"/>: page-locked host memory from <c>cuMemHostAlloc</c>, downloads on the compute stream, uploads
/// on the compute stream or, ahead, on the upload stream gated by events, so a page-locked upload runs beside the kernels queued after it.</summary>
/// <remarks>A tensor without a device buffer (never written by an op, or offloaded since) goes through <see cref="BackendHostRowTransfer"/>,
/// which binds one. The ahead copies share the upload stream with block streaming, so the scope that drains it drains these too.</remarks>
internal sealed class CudaHostRowTransfer : IHostRowTransfer
{
    private readonly CudaContext _context;
    private readonly nint _computeStream;
    private readonly nint _uploadStream;
    private readonly UploadFence _uploadFence;
    private readonly GpuTransferHelper.State _state;
    private readonly BackendHostRowTransfer _ops;

    public CudaHostRowTransfer(IBackend backend, CudaContext context, nint computeStream, nint uploadStream, GpuTransferHelper.State state)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(state);
        if (computeStream == 0 || uploadStream == 0 || computeStream == uploadStream)
            throw new ArgumentException("Row transfers need a compute stream and a distinct upload stream.", nameof(uploadStream));
        _context = context;
        _computeStream = computeStream;
        _uploadStream = uploadStream;
        _uploadFence = new UploadFence(uploadStream, Record, static stream => CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError());
        _state = state;
        _ops = new BackendHostRowTransfer(backend);
    }

    /// <inheritdoc/>
    public nint TryAllocatePinned(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(bytes, 1);
        Enter();
        return CudaDriverApi.cuMemHostAlloc(out nint host, (nuint)bytes, CudaDriverApi.CU_MEMHOSTALLOC_PORTABLE) == 0 ? host : 0;
    }

    /// <inheritdoc/>
    public void FreePinned(nint host)
    {
        Enter();
        _uploadFence.DrainIfNeeded();
        CudaDriverApi.cuMemFreeHost(host).ThrowOnError();
    }

    /// <inheritdoc/>
    public void Download(Tensor source, long firstRow, long rowCount, nint host)
    {
        BackendHostRowTransfer.CheckRows(source, firstRow, rowCount, host);
        Enter();
        if (!GpuTransferHelper.TryGetCachedDevice(source, out ulong device))
        {
            _ops.Download(source, firstRow, rowCount, host);
            return;
        }
        long rowBytes = RowBytes(source);
        CudaDriverApi.cuMemcpyDtoHAsync(host, device + (ulong)(firstRow * rowBytes), (nuint)(rowCount * rowBytes), _computeStream).ThrowOnError();
    }

    /// <inheritdoc/>
    public HostTransferToken Upload(nint host, Tensor target, long firstRow, long rowCount, bool ahead)
    {
        BackendHostRowTransfer.CheckRows(target, firstRow, rowCount, host);
        Enter();
        if (!GpuTransferHelper.TryGetCachedDevice(target, out ulong device))
            return _ops.Upload(host, target, firstRow, rowCount, ahead: false);
        long rowBytes = RowBytes(target);
        ulong destination = device + (ulong)(firstRow * rowBytes);
        nuint bytes = (nuint)(rowCount * rowBytes);
        if (!ahead)
        {
            CudaDriverApi.cuMemcpyHtoDAsync(destination, host, bytes, _computeStream).ThrowOnError();
            return HostTransferToken.None;
        }
        // The copy waits for the compute queued so far (the last reads of these rows), then runs beside what is queued after it.
        nint queued = Record(_computeStream);
        try
        {
            CudaDriverApi.cuStreamWaitEvent(_uploadStream, queued, CudaDriverApi.CU_EVENT_WAIT_DEFAULT).ThrowOnError();
        }
        finally
        {
            CudaDriverApi.cuEventDestroy(queued).ThrowOnError();
        }
        CudaDriverApi.cuMemcpyHtoDAsync(destination, host, bytes, _uploadStream).ThrowOnError();
        return _uploadFence.AfterCopy();
    }

    /// <inheritdoc/>
    public HostTransferToken Fence()
    {
        Enter();
        _uploadFence.DrainIfNeeded();
        return new HostTransferToken(Record(_computeStream));
    }

    /// <inheritdoc/>
    public void AwaitOnDevice(HostTransferToken token)
    {
        if (token.IsNone)
            return;
        Enter();
        CudaDriverApi.cuStreamWaitEvent(_computeStream, token.Handle, CudaDriverApi.CU_EVENT_WAIT_DEFAULT).ThrowOnError();
        CudaDriverApi.cuEventDestroy(token.Handle).ThrowOnError();
    }

    /// <inheritdoc/>
    public void WaitOnHost(HostTransferToken token)
    {
        if (token.IsNone)
            return;
        Enter();
        CudaDriverApi.cuEventSynchronize(token.Handle).ThrowOnError();
        CudaDriverApi.cuEventDestroy(token.Handle).ThrowOnError();
    }

    /// <inheritdoc/>
    public void Release(HostTransferToken token)
    {
        if (token.IsNone)
            return;
        Enter();
        CudaDriverApi.cuEventDestroy(token.Handle).ThrowOnError();
    }

    private static long RowBytes(Tensor tensor) => tensor.DType.ComputeByteCount(tensor.Shape[1]);

    private static nint Record(nint stream)
    {
        CudaDriverApi.cuEventCreate(out nint handle, CudaDriverApi.CU_EVENT_DISABLE_TIMING).ThrowOnError();
        try
        {
            CudaDriverApi.cuEventRecord(handle, stream).ThrowOnError();
        }
        catch
        {
            CudaDriverApi.cuEventDestroy(handle).ThrowOnError();
            throw;
        }
        return handle;
    }

    /// <summary>A queued upload needs either a completion token or a successful drain before its host rows can be freed.</summary>
    internal sealed class UploadFence(nint stream, Func<nint, nint> record, Action<nint> synchronize)
    {
        private int _failed, _drained;

        internal HostTransferToken AfterCopy()
        {
            try
            {
                return new HostTransferToken(record(stream));
            }
            catch (Exception failure)
            {
                Interlocked.Increment(ref _failed);
                try
                {
                    DrainIfNeeded();
                }
                catch (Exception drain)
                {
                    throw new AggregateException("CUDA row upload could neither be fenced nor drained.", failure, drain);
                }
                throw;
            }
        }

        /// <summary>A failed drain stays pending for the frame cache's teardown fence.</summary>
        internal void DrainIfNeeded()
        {
            int failed = Volatile.Read(ref _failed);
            if (failed == Volatile.Read(ref _drained)) return;
            synchronize(stream);
            Volatile.Write(ref _drained, failed);
        }
    }

    /// <summary>Binds this backend's transfer state and context to the calling thread, as the streaming cache does.</summary>
    private void Enter()
    {
        GpuTransferHelper.SetAmbient(_state);
        _context.EnsureCurrent();
    }
}
