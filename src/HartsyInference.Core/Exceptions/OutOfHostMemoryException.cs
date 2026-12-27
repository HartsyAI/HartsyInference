namespace HartsyInference.Core.Exceptions;

/// <summary>Thrown before a generation loads when the host weight copies its placement would hold exceed the machine's RAM less
/// the reserve, or before a clip's first frame when a cache it keeps on the host (FastFrames' offloaded frame cache) exceeds the host
/// memory available. Callers can catch this to offer a quantized build, fewer frames, another machine, or <c>vram.hostRamRefuse=false</c>.</summary>
public sealed class OutOfHostMemoryException : HartsyInferenceException
{
    /// <summary>The host bytes the run would hold (weight copies, or the host cache), in bytes.</summary>
    public long RequiredBytes { get; }

    /// <summary>The machine's host RAM as read, in bytes; 0 when it was not read.</summary>
    public long TotalBytes { get; }

    /// <summary>The host memory available when the run was refused, in bytes, for a refusal made against what is free rather than the machine's
    /// total; null otherwise.</summary>
    public long? AvailableBytes { get; }

    /// <summary>The request fit the last free reading before other in-flight reservations were deducted.
    /// A later attempt may succeed once those requests finish.</summary>
    public bool BlockedByReservation { get; init; }

    public OutOfHostMemoryException(string message, long requiredBytes, long totalBytes) : base(message)
    {
        RequiredBytes = requiredBytes;
        TotalBytes = totalBytes;
    }

    public OutOfHostMemoryException(string message, long requiredBytes, long totalBytes, long availableBytes) : this(message, requiredBytes, totalBytes)
    {
        AvailableBytes = availableBytes;
    }

    public OutOfHostMemoryException(string message) : base(message) { }

    public OutOfHostMemoryException(string message, Exception innerException) : base(message, innerException) { }
}
