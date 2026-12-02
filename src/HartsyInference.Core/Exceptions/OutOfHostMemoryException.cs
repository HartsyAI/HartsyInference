namespace HartsyInference.Core.Exceptions;

/// <summary>Thrown before a generation loads when the host weight copies its placement would hold exceed the machine's RAM less
/// the reserve. Callers can catch this to offer a quantized build, another machine, or <c>vram.hostRamRefuse=false</c>.</summary>
public sealed class OutOfHostMemoryException : HartsyInferenceException
{
    /// <summary>The host weight copies the run would hold, in bytes.</summary>
    public long RequiredBytes { get; }

    /// <summary>The machine's host RAM as read, in bytes.</summary>
    public long TotalBytes { get; }

    public OutOfHostMemoryException(string message, long requiredBytes, long totalBytes) : base(message)
    {
        RequiredBytes = requiredBytes;
        TotalBytes = totalBytes;
    }

    public OutOfHostMemoryException(string message) : base(message) { }

    public OutOfHostMemoryException(string message, Exception innerException) : base(message, innerException) { }
}
