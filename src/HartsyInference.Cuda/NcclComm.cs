using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

/// <summary>One driving thread for a group of distinct CUDA devices. Validate the transport before
/// publishing the communicator. An error after publication fails the request without replaying work.</summary>
public sealed class NcclComm : ICollectiveComm
{
    private static readonly TimeSpan ProbeTimeout = TimeSpan.FromSeconds(10);
    private static readonly TimeSpan OperationTimeout = TimeSpan.FromSeconds(120);
    private readonly CudaBackend[] _backends;
    private readonly nint[] _comms;
    private bool _disposed;

    internal NcclComm(IReadOnlyList<CudaBackend> backends)
    {
        if (backends.Count < 2 || backends.Select(b => b.Device.Ordinal).Distinct().Count() != backends.Count)
        {
            throw new ArgumentException("NCCL needs at least two distinct CUDA devices.", nameof(backends));
        }
        _backends = [.. backends];
        _comms = new nint[RankCount];
        CheckStatus(NcclApi.ncclGetUniqueId(out NcclApi.NcclUniqueId id), "GetUniqueId");
        try
        {
            Group("initialization", () =>
            {
                for (int i = 0; i < RankCount; i++)
                {
                    _backends[i].BindAmbient();
                    NcclApi.Config config = NcclApi.Config.NonBlocking;
                    CheckSubmission(NcclApi.ncclCommInitRankConfig(out _comms[i], RankCount, id, i, ref config), "CommInitRankConfig");
                }
            }, OperationTimeout, waitForStreams: false);
            Probe();
        }
        catch (Exception failure)
        {
            Abort(failure);
            throw;
        }
    }

    /// <inheritdoc/>
    public int RankCount => _backends.Length;

    /// <inheritdoc/>
    public string Transport => "nccl";

    /// <inheritdoc/>
    public void AllReduceSum(IReadOnlyList<Tensor> buffers)
    {
        ThrowIfDisposed();
        CollectiveLayout.ValidateUniform(buffers, RankCount, nameof(buffers));
        Exchange(buffers, buffers, null, OperationTimeout, reduce: true);
    }

    /// <inheritdoc/>
    public void AllGather(IReadOnlyList<Tensor> sendBuffers, IReadOnlyList<Tensor> recvBuffers)
    {
        ThrowIfDisposed();
        CollectiveLayout.ValidateGather(sendBuffers, recvBuffers, RankCount);
        Exchange(sendBuffers, recvBuffers, null, OperationTimeout);
    }

    /// <inheritdoc/>
    public void AllToAll(IReadOnlyList<Tensor> sendBuffers, IReadOnlyList<Tensor> recvBuffers, long[,] elementCounts)
    {
        ThrowIfDisposed();
        AllToAllLayout.Validate(RankCount, sendBuffers, recvBuffers, elementCounts);
        Exchange(sendBuffers, recvBuffers, elementCounts, OperationTimeout);
    }

    private void Probe()
    {
        // NCCL can defer transport setup until the first collective. Exercise the same streams,
        // allocator and readback path as a model before returning this communicator to the caller.
        Tensor[] values = new Tensor[RankCount];
        try
        {
            for (int i = 0; i < RankCount; i++)
            {
                values[i] = new Tensor(new TensorShape(1), DType.F32);
                values[i].AsSpan<float>()[0] = i + 1;
            }
            Exchange(values, values, null, ProbeTimeout, reduce: true);
            float expected = RankCount * (RankCount + 1) / 2f;
            for (int i = 0; i < RankCount; i++)
            {
                if (values[i].AsReadOnlySpan<float>()[0] != expected)
                {
                    throw new TransportException($"NCCL transport probe returned an incorrect reduction on rank {i}.");
                }
            }
        }
        finally
        {
            foreach (Tensor tensor in values) tensor?.Dispose();
        }
    }

    private void Exchange(IReadOnlyList<Tensor> send, IReadOnlyList<Tensor> receive, long[,]? counts, TimeSpan timeout, bool reduce = false)
    {
        NcclApi.DataType dtype = MapDtype(send[0].DType);
        ulong[] src = new ulong[RankCount];
        ulong[] dst = new ulong[RankCount];
        nuint[] sizes = new nuint[RankCount];
        string operation = counts is not null ? "AllToAll" : reduce ? "AllReduce" : "AllGather";
        try
        {
            for (int i = 0; i < RankCount; i++)
            {
                _backends[i].BindAmbient();
                src[i] = GpuTransferHelper.CopyToDevice(send[i]);
                sizes[i] = checked((nuint)(receive[i].ElementCount * receive[i].DType.SizeInBytes));
                dst[i] = GpuTransferHelper.AllocateDevice(sizes[i]);
                if (counts is not null)
                {
                    CudaDriverApi.cuMemsetD8Async(dst[i], 0, sizes[i], _backends[i].Stream.Handle).ThrowOnError();
                }
            }
            Group(operation, () =>
            {
                for (int i = 0; i < RankCount; i++)
                {
                    _backends[i].BindAmbient();
                    if (counts is not null)
                    {
                        EnqueuePairs(i, counts, src[i], dst[i], dtype, (ulong)send[i].DType.SizeInBytes);
                        continue;
                    }
                    nuint count = (nuint)send[i].ElementCount;
                    nint stream = _backends[i].Stream.Handle;
                    int status = reduce
                        ? NcclApi.ncclAllReduce(src[i], dst[i], count, dtype, NcclApi.RedOp.Sum, _comms[i], stream)
                        : NcclApi.ncclAllGather(src[i], dst[i], count, dtype, _comms[i], stream);
                    CheckSubmission(status, operation);
                }
            }, timeout, waitForStreams: true);

            // A cached input can alias another tensor. Publish fresh outputs only after *all*
            // ranks finish. Clear transferred pointers so rollback cannot free them twice.
            for (int i = 0; i < RankCount; i++)
            {
                _backends[i].BindAmbient();
                GpuTransferHelper.FreeDevice(src[i]);
                src[i] = 0;
                GpuTransferHelper.CacheActivation(receive[i], dst[i], sizes[i]);
                dst[i] = 0;
            }
        }
        catch (Exception failure)
        {
            // Visit the remaining ranks even after a device fault. An incomplete cleanup
            // prevents the factory from reusing the backends for a fallback.
            ReleaseRanks(RankCount, failure, i =>
            {
                if (dst[i] == 0 && src[i] == 0) return;
                _backends[i].BindAmbient();
                try
                {
                    GpuTransferHelper.FreeDevice(dst[i]);
                }
                finally
                {
                    GpuTransferHelper.FreeDevice(src[i]);
                }
            });
            throw;
        }
    }

    private void EnqueuePairs(int i, long[,] counts, ulong src, ulong dst, NcclApi.DataType dtype, ulong size)
    {
        nint stream = _backends[i].Stream.Handle;
        for (int j = 0; j < RankCount; j++)
        {
            if (counts[i, j] != 0)
            {
                ulong ptr = src + (ulong)AllToAllLayout.SendOffset(counts, i, j) * size;
                CheckSubmission(NcclApi.ncclSend(ptr, (nuint)counts[i, j], dtype, j, _comms[i], stream), "Send");
            }
            if (counts[j, i] != 0)
            {
                ulong ptr = dst + (ulong)AllToAllLayout.RecvOffset(counts, j, i) * size;
                CheckSubmission(NcclApi.ncclRecv(ptr, (nuint)counts[j, i], dtype, j, _comms[i], stream), "Recv");
            }
        }
    }

    private void Group(string operation, Action enqueue, TimeSpan timeout, bool waitForStreams)
    {
        try
        {
            CheckStatus(NcclApi.ncclGroupStart(), "GroupStart");
            int status;
            try
            {
                enqueue();
            }
            finally
            {
                // Group state is thread-local. Always balance a successful start, even on a partial submission.
                status = NcclApi.ncclGroupEnd();
            }
            CheckSubmission(status, "GroupEnd");
            WaitForGroup(operation, RankCount, timeout, ReadStatus, waitForStreams ? StreamComplete : null);
        }
        catch (Exception failure)
        {
            Abort(failure);
            throw;
        }
    }

    internal static void WaitForGroup(string operation, int ranks, TimeSpan timeout, Func<int, int> readStatus, Func<int, bool>? streamComplete)
    {
        long start = Stopwatch.GetTimestamp();
        SpinWait wait = new();
        while (true)
        {
            // A nonblocking GroupEnd can return before kernels have been enqueued. No CUDA
            // stream calls are safe until every communicator reports successful submission.
            int pending = -1, count = 0;
            for (int i = 0; i < ranks; i++)
            {
                int status = readStatus(i);
                if (status == NcclApi.InProgress)
                {
                    pending = i;
                    count++;
                }
                else CheckStatus(status, operation);
            }
            bool submitting = pending >= 0;
            if (!submitting && streamComplete is not null)
            {
                for (int i = 0; i < ranks; i++)
                {
                    if (streamComplete(i)) continue;
                    pending = i;
                    count++;
                }
            }
            if (pending < 0) return;
            if (Stopwatch.GetElapsedTime(start) >= timeout)
            {
                string phase = submitting ? "NCCL submission" : "CUDA stream completion";
                throw new TimeoutException($"NCCL {operation} timed out after {timeout.TotalSeconds:g} s waiting for {phase}. "
                    + $"{count}/{ranks} ranks pending, including rank {pending}.");
            }
            wait.SpinOnce();
        }
    }

    internal sealed class TransportException(string message) : Exception(message);

    private static void CheckStatus(int status, string operation)
    {
        if (status == NcclApi.Success) return;
        // ncclUnhandledCudaError may indicate a poisoned device. Preserve it as a CUDA
        // failure instead of treating it as an unavailable transport.
        if (status == NcclApi.UnhandledCudaError) NcclApi.Check(status, operation);
        throw new TransportException($"NCCL {operation} failed. {NcclApi.ErrorString(status)}");
    }

    private static void CheckSubmission(int status, string operation)
    {
        if (status != NcclApi.InProgress) CheckStatus(status, operation);
    }

    private int ReadStatus(int i)
    {
        CheckStatus(NcclApi.ncclCommGetAsyncError(_comms[i], out int status), "CommGetAsyncError");
        return status;
    }

    private bool StreamComplete(int i)
    {
        _backends[i].BindAmbient();
        return _backends[i].Stream.IsComplete();
    }

    private void Abort(Exception failure)
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseRanks(RankCount, failure, i =>
        {
            if (_comms[i] != 0) CheckStatus(NcclApi.ncclCommAbort(_comms[i]), "CommAbort");
        });
    }

    internal static void ReleaseRanks(int ranks, Exception failure, Action<int> release)
    {
        List<Exception>? errors = null;
        for (int i = ranks - 1; i >= 0; i--)
        {
            try
            {
                release(i);
            }
            catch (Exception error)
            {
                (errors ??= [failure]).Add(error);
            }
        }
        if (errors is not null) throw new AggregateException("NCCL cleanup failed.", errors);
    }

    private static NcclApi.DataType MapDtype(DType dtype)
    {
        if (dtype == DType.F32) return NcclApi.DataType.Float32;
        if (dtype == DType.F16) return NcclApi.DataType.Float16;
        if (dtype == DType.BF16) return NcclApi.DataType.Bfloat16;
        throw new ArgumentException($"Collectives over dtype {dtype} are not supported (F32/F16/BF16 only).");
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        foreach (nint comm in _comms)
        {
            if (comm != 0)
            {
                _ = NcclApi.ncclCommDestroy(comm);
            }
        }
    }
}
