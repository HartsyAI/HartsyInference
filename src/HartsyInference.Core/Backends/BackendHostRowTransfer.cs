using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

/// <summary>The <see cref="IHostRowTransfer"/> of a backend without transfers of its own: a download slices the rows into a tensor and reads it
/// back, an upload scatters a view of the host rows; both return once done, so no token ever needs a wait and nothing is page-locked.</summary>
public sealed unsafe class BackendHostRowTransfer(IBackend backend) : IHostRowTransfer
{
    private readonly IBackend _backend = backend ?? throw new ArgumentNullException(nameof(backend));

    /// <summary>The backend's own transfers when it has them, else these.</summary>
    public static IHostRowTransfer For(IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return backend.HostRowTransfer ?? new BackendHostRowTransfer(backend);
    }

    /// <inheritdoc/>
    public nint TryAllocatePinned(long bytes) => 0;

    /// <inheritdoc/>
    public void FreePinned(nint host) =>
        throw new InvalidOperationException("This transfer allocates no page-locked memory, so it frees none.");

    /// <inheritdoc/>
    public void Download(Tensor source, long firstRow, long rowCount, nint host)
    {
        CheckRows(source, firstRow, rowCount, host);
        using Tensor rows = new(new TensorShape(rowCount, source.Shape[1]), source.DType);
        StridedCopies.SliceAxis(_backend, rows, source, axis: 0, firstRow, rowCount);
        // A backend that records ops for a later submit has run the slice once this returns.
        _backend.Sync();
        ReadOnlySpan<byte> bytes = rows.AsReadOnlySpan<byte>();
        bytes.CopyTo(new Span<byte>((void*)host, bytes.Length));
    }

    /// <inheritdoc/>
    public HostTransferToken Upload(nint host, Tensor target, long firstRow, long rowCount, bool ahead)
    {
        CheckRows(target, firstRow, rowCount, host);
        using Tensor view = new((void*)host, new TensorShape(rowCount, target.Shape[1]), target.DType);
        StridedCopies.ScatterAxis(_backend, target, view, axis: 0, firstRow);
        // The host rows may be written by the next download as soon as this returns, so the scatter must have read them.
        _backend.Sync();
        return HostTransferToken.None;
    }

    /// <inheritdoc/>
    public HostTransferToken Fence() => HostTransferToken.None;

    /// <inheritdoc/>
    public void AwaitOnDevice(HostTransferToken token) { }

    /// <inheritdoc/>
    public void WaitOnHost(HostTransferToken token) { }

    /// <inheritdoc/>
    public void Release(HostTransferToken token) { }

    /// <summary>Checks a rows call against a token-major <c>[rows, width]</c> tensor.</summary>
    /// <exception cref="ArgumentException">The tensor is not rank 2, the range leaves it, or the host pointer is null.</exception>
    public static void CheckRows(Tensor tensor, long firstRow, long rowCount, nint host)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (host == 0)
            throw new ArgumentException("The host memory is null.", nameof(host));
        if (tensor.Shape.Rank != 2)
            throw new ArgumentException($"Row copies take a token-major [rows, width] tensor; got {tensor.Shape}.", nameof(tensor));
        if (firstRow < 0 || rowCount < 1 || firstRow + rowCount > tensor.Shape[0])
            throw new ArgumentOutOfRangeException(nameof(rowCount), $"Rows [{firstRow}, +{rowCount}) leave the tensor's {tensor.Shape[0]} rows.");
    }
}
