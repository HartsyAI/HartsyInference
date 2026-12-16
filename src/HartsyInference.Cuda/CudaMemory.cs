using System.Collections.Concurrent;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;

namespace HartsyInference.Cuda;

/// <summary>GPU memory allocation and transfer helpers wrapping CUDA Driver API memory functions.</summary>
public static class CudaMemory
{
    /// <summary>Allocator OOM-retry sequences begun on this thread. A caller that snapshots it can tell "this call hit memory pressure" from a deterministic driver fault.</summary>
    [ThreadStatic] private static long _oomRetries;
    internal static long OomRetries { get => _oomRetries; private set => _oomRetries = value; }

    /// <summary>Resolves the calling thread's OWNING BACKEND's compute stream via <see cref="GpuTransferHelper"/>'s ambient state (0 = none; falls back to the synchronous allocator). The old per-context stream registry could not tell two same-device backends apart (they share the primary context handle), so backend A's transients allocated/freed on backend B's stream — the same class of cross-stream poison the registry was originally built to stop across devices.</summary>
    private static nint ResolveStream() => GpuTransferHelper.ResolvedStreamHandle;

    /// <summary>Allocates <b>transient</b> device memory (op outputs, dtype casts, scratch) and returns a device pointer. Routes through the stream-ordered pool (<c>cuMemAllocAsync</c> on the compute stream) so the memory is reused by the matching <c>cuMemFreeAsync</c> frees in <see cref="GpuTransferHelper.FreeDevice"/> — the previous mix of synchronous <c>cuMemAlloc</c> here with async frees there sent freed bytes into the pool where subsequent sync allocs couldn't see them, so the GPU "filled up" and every op OOM-retried with a full stream-drain + pool-trim (the cause of the Ideogram-4 ~100s/step thrash on a near-full A100). This mirrors the fix already applied to the streaming weight cache. Persistent buffers (resident weights, cuBLAS workspaces) freed via synchronous <see cref="Free"/> must use <see cref="AllocatePersistent"/> instead.</summary>
    public static ulong Allocate(nuint byteSize)
    {
        nint stream = ResolveStream();
        if (stream != 0)
            return AllocateAsync(byteSize, stream);
        return AllocatePersistent(byteSize);
    }

    /// <summary>Allocates <b>persistent</b> device memory with the synchronous driver allocator (<c>cuMemAlloc</c>), to be released with the synchronous <see cref="Free"/>. Use for buffers that live for the whole model/session (resident weights, cuBLAS workspaces) — keeping them out of the churning stream-ordered pool. On OOM, drains the active streams and trims the pool back to the driver before retrying once.</summary>
    public static ulong AllocatePersistent(nuint byteSize)
    {
        int result = CudaDriverApi.cuMemAlloc(out ulong dptr, byteSize);
        if (result == 2) // CUDA_ERROR_OUT_OF_MEMORY
        {
            // Log pre-retry state so we can see exactly how much the driver thinks is free
            // vs how much we asked for. This is the only way to distinguish "genuinely OOM"
            // from "memory stuck in stream-ordered pool" without a debugger attached.
            OomRetries++;
            LogOomDiagnostic("OOM on first attempt", byteSize);
            GpuTransferHelper.SyncStreamsAndReleasePool();
            int retryResult = CudaDriverApi.cuMemAlloc(out dptr, byteSize);
            if (retryResult != 0)
            {
                LogOomDiagnostic("OOM after sync+pool-trim retry", byteSize);
                ThrowExhausted(retryResult, byteSize);
            }
        }
        else
        {
            result.ThrowOnError();
        }
        return dptr;
    }

    /// <summary>Throws for a terminal allocation failure, surfacing a genuine exhaustion as the typed <see cref="OutOfVramException"/> (carrying requested vs free bytes) rather than a bare CUDA error 2.</summary>
    /// <remarks>Callers that can degrade — the VRAM planner re-planning to a streamed layout, the graph arena falling
    /// back to un-arena'd allocation, the service layer reclaiming device memory before rethrowing — need to
    /// distinguish "the card is full" from "the driver is broken". Every other error code stays a
    /// <see cref="CudaException"/>: those are bugs, not capacity, and must not be caught by a capacity handler.</remarks>
    private static void ThrowExhausted(int result, nuint requested)
    {
        if (result != 2) // not CUDA_ERROR_OUT_OF_MEMORY
        {
            result.ThrowOnError();
            return;
        }
        // Reporting free bytes is a nicety; raising the TYPED exception is load-bearing (it is what the
        // service layer's reclaim and the VRAM planner's re-plan key off). A poisoned context makes further
        // driver calls fail, so a failed query must degrade to 0 rather than throw over the real error.
        long freeBytes = 0, totalBytes = 0;
        try
        {
            (freeBytes, totalBytes) = GetMemInfo();
        }
        catch
        {
            // Deliberately swallowed: see above — losing the number is survivable, losing the type is not.
        }
        throw new OutOfVramException((long)requested, freeBytes, totalBytes);
    }

    /// <summary>Emits a one-line diagnostic showing requested bytes alongside the driver's view of free / total VRAM. Best-effort: a failure here is swallowed so it can never mask the real allocation failure that triggered the call.</summary>
    private static void LogOomDiagnostic(string stage, nuint requested)
    {
        try
        {
            int infoResult = CudaDriverApi.cuMemGetInfo(out nuint freeBytes, out nuint totalBytes);
            if (infoResult == 0)
            {
                double reqMb = requested / (1024.0 * 1024.0);
                double freeMb = freeBytes / (1024.0 * 1024.0);
                double totalMb = totalBytes / (1024.0 * 1024.0);
                double freePct = (double)freeBytes / totalBytes * 100;
                Logs.Warning($"[CudaMemory] {stage}: requested={reqMb:F1} MB, free={freeMb:F1} MB, total={totalMb:F1} MB ({freePct:F1}% free)");
            }
            else
            {
                Logs.Warning($"[CudaMemory] {stage}: requested={requested / (1024.0 * 1024.0):F1} MB, cuMemGetInfo failed (err={infoResult})");
            }
        }
        catch
        {
            // Diagnostic must never throw — the caller is already on an error path.
        }
    }

    /// <summary>Returns (free, total) device memory in bytes via <c>cuMemGetInfo</c>. (0,0) on failure.</summary>
    public static (long FreeBytes, long TotalBytes) GetMemInfo()
    {
        if (CudaDriverApi.cuMemGetInfo(out nuint freeBytes, out nuint totalBytes) == 0)
            return ((long)freeBytes, (long)totalBytes);
        return (0, 0);
    }

    /// <summary>Frees device memory.</summary>
    public static void Free(ulong dptr)
    {
        if (dptr != 0)
        {
            CudaDriverApi.cuMemFree(dptr).ThrowOnError();
        }
    }

    /// <summary>Copies bytes from host to device; complete on return.</summary>
    public static unsafe void CopyHostToDevice(ulong dst, void* src, nuint byteSize)
    {
        nint stream = OwnStream();
        CudaDriverApi.cuMemcpyHtoDAsync(dst, (nint)src, byteSize, stream).ThrowOnError();
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
    }

    /// <summary>Copies bytes from device to host; complete on return.</summary>
    public static unsafe void CopyDeviceToHost(void* dst, ulong src, nuint byteSize)
    {
        nint stream = OwnStream();
        CudaDriverApi.cuMemcpyDtoHAsync((nint)dst, src, byteSize, stream).ThrowOnError();
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
    }

    /// <summary>Copies bytes between device pointers; complete on return. NOT legal during stream capture — hot paths use <see cref="CopyDeviceToDeviceAsync"/>.</summary>
    public static void CopyDeviceToDevice(ulong dst, ulong src, nuint byteSize)
    {
        nint stream = OwnStream();
        CudaDriverApi.cuMemcpyDtoDAsync(dst, src, byteSize, stream).ThrowOnError();
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
    }

    /// <summary>Stream-ordered device-to-device copy (capture-legal; no host serialization).</summary>
    public static void CopyDeviceToDeviceAsync(ulong dst, ulong src, nuint byteSize, nint stream)
    {
        CudaDriverApi.cuMemcpyDtoDAsync(dst, src, byteSize, stream).ThrowOnError();
    }

    /// <summary>Zeros device memory; complete on return.</summary>
    public static void Zero(ulong dptr, nuint byteSize)
    {
        nint stream = OwnStream();
        CudaDriverApi.cuMemsetD8Async(dptr, 0, byteSize, stream).ThrowOnError();
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
    }

    /// <summary>Fills device memory with a 32-bit value (e.g., float pattern); complete on return.</summary>
    public static void Fill32(ulong dptr, uint value, nuint count)
    {
        nint stream = OwnStream();
        CudaDriverApi.cuMemsetD32Async(dptr, value, count, stream).ThrowOnError();
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
    }

    /// <summary>The calling backend's compute stream for a synchronous transfer, or the legacy stream with no backend.</summary>
    /// <remarks>Never the legacy stream while a backend exists: in a context where any blocking stream is capturing, a
    /// legacy-stream call fails and invalidates that capture, whichever engine on the GPU made it.</remarks>
    private static nint OwnStream() => GpuTransferHelper.CurrentState.StreamHandle;

    /// <summary>Allocates device memory asynchronously on the given stream. Mirrors <see cref="Allocate"/>'s OOM retry: if the stream-ordered allocator can't satisfy the request, drain everything and trim the pool, then retry once.</summary>
    // Capture-window alloc/free tracker (diagnostic): during step-graph capture, every cuMemAllocAsync
    // becomes a graph allocation whose lifetime the graph owns — an alloc without a matching captured free
    // leaks one launch's worth of memory permanently when the graph is destroyed. Enabled by
    // CudaBackend.StepGraphBegin, reported at EndAndLaunch. Lives on GpuTransferHelper.State (per backend) —
    // see that field's doc for why a process-wide version was wrong with two live backends.
    public static ulong AllocateAsync(nuint byteSize, nint stream)
    {
        int result = CudaDriverApi.cuMemAllocAsync(out ulong dptr, byteSize, stream);
        if (result == 0)
        {
            GpuTransferHelper.NoteLargeAllocation(byteSize);
            GpuTransferHelper.State s = GpuTransferHelper.CurrentState;
            if (s.TrackCaptureWindow)
            {
                lock (s.CaptureAllocs)
                {
                    // Record the allocating stream: only allocations on the CAPTURING stream become graph
                    // memory nodes (invalidated if the capture aborts). The streaming weight cache uploads on
                    // a separate, non-capturing upload stream — those are real allocations regardless of
                    // whether the compute stream happens to be capturing, and PurgeAbortedCaptureAllocs must
                    // never touch them.
                    s.CaptureAllocs[dptr] = (byteSize, stream);
                    s.CaptureAllocBytes += (long)byteSize;
                    s.CaptureAllocCount++;
                }
            }
        }
        if (result == 2) // CUDA_ERROR_OUT_OF_MEMORY
        {
            GpuTransferHelper.State owner = GpuTransferHelper.CurrentState;
            // Every recovery below synchronizes, which invalidates an open capture on this stream. Fail instead: the
            // capture's owner falls back to an eager step, where the same recovery is legal.
            if ((owner.TrackCaptureWindow && stream == owner.StreamHandle) || StreamCaptures(stream))
            {
                LogOomDiagnostic("OOM inside a step-graph capture", byteSize);
                ThrowExhausted(result, byteSize);
            }
            OomRetries++;
            LogOomDiagnostic("OOM on async first attempt", byteSize);
            GpuTransferHelper.SyncStreamsAndReleasePool();
            int retryResult = CudaDriverApi.cuMemAllocAsync(out dptr, byteSize, stream);
            if (retryResult == 2)
            {
                // The driver holds lazily-reclaimable caches (measured: ~4.5 GB of destroyed CUDA-graph
                // memory after a step-graph session — reported as USED by cuMemGetInfo, untouched by
                // cuMemPoolTrimTo/cuDeviceGraphMemTrim) that it releases ONLY under synchronous allocation
                // pressure, never to grow a stream-ordered pool. Probe-allocate the requested size with
                // cuMemAlloc to force the reclaim, free the probe, then let the pool grow into it.
                if (CudaDriverApi.cuMemAlloc(out ulong probe, byteSize) == 0)
                {
                    CudaDriverApi.cuMemFree(probe);
                    LogOomDiagnostic("async retry after sync-probe reclaim", byteSize);
                    retryResult = CudaDriverApi.cuMemAllocAsync(out dptr, byteSize, stream);
                }
            }
            if (retryResult == 2)
            {
                // Last resort before failing: surrender the weight-cast cache (pure, rebuildable) — its
                // opportunistic use of free VRAM must never make an allocation fail that would otherwise
                // succeed (gemma-2's 2.25 GB scaled-embed alloc vs prefill cast caching, 2026-07-23).
                long released = GpuTransferHelper.EvictAllWeightCasts();
                if (released > 0)
                {
                    GpuTransferHelper.SyncStreamsAndReleasePool();
                    LogOomDiagnostic($"async retry after cast-cache eviction ({released >> 20} MB released)", byteSize);
                    retryResult = CudaDriverApi.cuMemAllocAsync(out dptr, byteSize, stream);
                }
            }
            if (retryResult != 0)
            {
                LogOomDiagnostic("OOM after async sync+pool-trim retry", byteSize);
                ThrowExhausted(retryResult, byteSize);
            }
        }
        else
        {
            result.ThrowOnError();
        }
        return dptr;
    }

    /// <summary>True when <paramref name="stream"/> is recording a graph; a failed query reads as capturing, since a recovery that synchronizes
    /// is then unsafe either way.</summary>
    private static bool StreamCaptures(nint stream) =>
        stream != 0 && (CudaDriverApi.cuStreamIsCapturing(stream, out int status) != 0 || status != 0);

    /// <summary>Raises a graph operation's CUDA_ERROR_OUT_OF_MEMORY as the typed <see cref="OutOfVramException"/>, so an owner that can run its
    /// step eagerly tells device memory pressure from a refused capture; every other code stays a <see cref="CudaException"/>.</summary>
    internal static void ThrowOnGraphError(int result, string operation)
    {
        if (result == 0) return;
        if (result == 2)
        {
            LogOomDiagnostic($"OOM in {operation}", 0);
            ThrowExhausted(result, 0);
        }
        result.ThrowOnError();
    }

    /// <summary>Frees device memory asynchronously on the given stream.</summary>
    public static void FreeAsync(ulong dptr, nint stream)
        => FreeAsync(dptr, stream, GpuTransferHelper.CurrentState);

    /// <summary>Explicit-owner variant for teardown after the State has been excluded from implicit routing.</summary>
    internal static void FreeAsync(ulong dptr, nint stream, GpuTransferHelper.State state)
    {
        if (dptr != 0)
        {
            // A free inside a capture is recorded into the graph, so the graph no longer owns the buffer and must not free it again.
            state.CaptureGraphAllocations?.Remove(dptr);
            if (state.TrackCaptureWindow)
            {
                lock (state.CaptureAllocs)
                {
                    if (state.CaptureAllocs.Remove(dptr, out (nuint bytes, nint stream) info))
                    {
                        state.CaptureFreeBytes += (long)info.bytes;
                        state.CaptureFreeCount++;
                    }
                    else
                    {
                        // A free node for memory the graph does NOT own replays on EVERY launch — the
                        // buffer's real owner is left pointing at freed, reusable memory. Surface it.
                        Logs.Warning($"[Cuda] step-graph capture recorded a FREE of external device ptr 0x{dptr:X} — " +
                            "the captured graph will re-free it on every replay.");
                    }
                }
            }
            CudaDriverApi.cuMemFreeAsync(dptr, stream).ThrowOnError();
        }
    }

    /// <summary>Copies host to device asynchronously on the given stream. Host memory must be pinned.</summary>
    public static unsafe void CopyHostToDeviceAsync(ulong dst, void* src, nuint byteSize, nint stream)
    {
        CudaDriverApi.cuMemcpyHtoDAsync(dst, (nint)src, byteSize, stream).ThrowOnError();
    }

    /// <summary>Copies device to host asynchronously on the given stream. Host memory must be pinned.</summary>
    public static unsafe void CopyDeviceToHostAsync(void* dst, ulong src, nuint byteSize, nint stream)
    {
        CudaDriverApi.cuMemcpyDtoHAsync((nint)dst, src, byteSize, stream).ThrowOnError();
    }
}
