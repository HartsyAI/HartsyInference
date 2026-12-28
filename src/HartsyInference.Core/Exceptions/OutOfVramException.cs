namespace HartsyInference.Core.Exceptions;

/// <summary>Thrown when an operation cannot be completed because there is not enough GPU VRAM available. Callers can catch this to fall back to tiled processing, CPU offloading, or rejecting the request.</summary>
public sealed class OutOfVramException : HartsyInferenceException
{
    /// <summary>Amount of VRAM requested, in bytes.</summary>
    public long RequestedBytes { get; }

    /// <summary>Amount of VRAM available at the time of the error, in bytes.</summary>
    public long AvailableBytes { get; }

    /// <summary>True when the failure ended a stage that already tried its smallest memory plan, so running the whole job again under the same conditions cannot succeed.
    /// Whoever knows the next run will leave that stage more room (<see cref="Memory.Vram.StageResidency.Fail"/>) clears it.</summary>
    public bool RetryCannotHelp { get; set; }

    /// <summary>The engine rejected a claim before allocation. Unlike a failed driver call, this cannot
    /// leave a partial upload to clean up. Retry policy alone does not distinguish the two.</summary>
    internal bool IsAdmissionRefusal { get; }

    /// <summary>Records a memory plan rejected before allocation. Use the numeric overloads for a driver allocation failure.</summary>
    public OutOfVramException(string message, long requestedBytes, long availableBytes) : base(message)
    {
        RequestedBytes = requestedBytes;
        AvailableBytes = availableBytes;
        IsAdmissionRefusal = true;
        RetryCannotHelp = true;
    }

    public OutOfVramException(long requestedBytes, long availableBytes)
        : this(requestedBytes, availableBytes, 0) { }

    /// <summary>A driver refusal. Free can exceed the request: near-full, the driver reports memory it will not hand out.</summary>
    public OutOfVramException(long requestedBytes, long availableBytes, long totalBytes)
        : base(totalBytes > 0
            ? $"Out of VRAM: the driver refused a {requestedBytes / (1024 * 1024)} MB allocation; {availableBytes / (1024 * 1024)} MB of {totalBytes / (1024 * 1024)} MB was free."
            : $"Out of VRAM: the driver refused a {requestedBytes / (1024 * 1024)} MB allocation; {availableBytes / (1024 * 1024)} MB was free.")
    {
        RequestedBytes = requestedBytes;
        AvailableBytes = availableBytes;
    }

    /// <summary>The out-of-VRAM failure in <paramref name="error"/> or anywhere in its exception tree (inner exceptions and every
    /// <see cref="AggregateException"/> branch, up to eight levels deep), or null.</summary>
    public static OutOfVramException? FindIn(Exception? error) => FindIn(error, 0);

    private static OutOfVramException? FindIn(Exception? error, int depth)
    {
        if (error is null || depth > 8)
        {
            return null;
        }
        if (error is OutOfVramException outOfVram)
        {
            return outOfVram;
        }
        if (error is AggregateException aggregate)
        {
            foreach (Exception inner in aggregate.InnerExceptions)
            {
                if (FindIn(inner, depth + 1) is { } found)
                {
                    return found;
                }
            }
            return null;
        }
        return FindIn(error.InnerException, depth + 1);
    }

    public OutOfVramException(string message) : base(message) { }

    public OutOfVramException(string message, Exception innerException) : base(message, innerException) { }
}
