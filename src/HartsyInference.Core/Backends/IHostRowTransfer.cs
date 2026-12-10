using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

/// <summary>Copies between host memory and rows of a token-major <c>[rows, width]</c> device tensor, for state a model keeps on the host
/// between uses (an offloaded KV cache). Copies are queued in the order of the backend's compute, so an op queued after a copy sees it, and
/// a copy queued after an op reads what the op wrote. The host memory is the caller's and must outlive every copy that reads or writes it.</summary>
/// <remarks>A backend without its own transfers is served by <see cref="BackendHostRowTransfer"/>, which goes through ordinary ops and
/// returns once each copy is done.</remarks>
public interface IHostRowTransfer
{
    /// <summary>Page-locked host memory of <paramref name="bytes"/> the device copies from and to directly, or 0 when the backend has none
    /// or refuses it (the caller then uses ordinary memory). Free it with <see cref="FreePinned"/>.</summary>
    nint TryAllocatePinned(long bytes);

    /// <summary>Frees memory from <see cref="TryAllocatePinned"/>. Every copy that touches it must be finished: wait on host for the tokens of the
    /// ahead copies that read it and for a <see cref="Fence"/> after the last copy queued in compute order.</summary>
    void FreePinned(nint host);

    /// <summary>Queues a copy of rows <c>[firstRow, firstRow + rowCount)</c> of <paramref name="source"/> to <paramref name="host"/>. The host
    /// bytes are complete once a <see cref="Fence"/> taken after this call is waited for with <see cref="WaitOnHost"/>.</summary>
    void Download(Tensor source, long firstRow, long rowCount, nint host);

    /// <summary>Queues a copy of <paramref name="rowCount"/> rows from <paramref name="host"/> into rows from <paramref name="firstRow"/> of
    /// <paramref name="target"/>, which must already hold device storage (written by an op). In compute order it returns
    /// <see cref="HostTransferToken.None"/>. With <paramref name="ahead"/> on a backend that can, the copy runs beside the compute queued after it,
    /// once the compute queued before it is done, and the returned token must reach <see cref="AwaitOnDevice"/> before an op reads the rows
    /// (or <see cref="Release"/> when the rows are abandoned); a backend that cannot returns <see cref="HostTransferToken.None"/> in compute order.
    /// Ahead copies complete in the order they were queued, so a later ahead token covers an earlier one.</summary>
    HostTransferToken Upload(nint host, Tensor target, long firstRow, long rowCount, bool ahead);

    /// <summary>A point in compute order after everything queued so far; <see cref="HostTransferToken.None"/> when every copy is already done.</summary>
    HostTransferToken Fence();

    /// <summary>Makes the ops queued from now on wait for <paramref name="token"/>, and consumes it.</summary>
    void AwaitOnDevice(HostTransferToken token);

    /// <summary>Blocks until <paramref name="token"/> is reached, and consumes it.</summary>
    void WaitOnHost(HostTransferToken token);

    /// <summary>Consumes <paramref name="token"/> without waiting.</summary>
    void Release(HostTransferToken token);
}
