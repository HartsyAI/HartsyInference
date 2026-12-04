using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Core.Backends;

/// <summary>One device-memory reading: the driver's free and total bytes, the stream-ordered pool's reserved and handed-out
/// bytes, and the bytes the residency cache holds for weights (with their cached casts) and for activations. A figure the
/// backend cannot report is -1.</summary>
public readonly record struct DeviceMemoryUsage(long FreeBytes, long TotalBytes, long PoolReservedBytes, long PoolUsedBytes,
    long WeightBytes, long ActivationBytes)
{
    /// <summary>The reading as a log fragment; a figure the backend does not report is left out.</summary>
    public string Describe()
    {
        string text = $"free {ByteFormat.Mb(FreeBytes)} of {ByteFormat.Mb(TotalBytes)}";
        if (PoolReservedBytes >= 0) text += $", pool reserved {ByteFormat.Mb(PoolReservedBytes)} (used {ByteFormat.Mb(PoolUsedBytes)})";
        if (WeightBytes >= 0) text += $", weights {ByteFormat.Mb(WeightBytes)}";
        if (ActivationBytes >= 0) text += $", activations {ByteFormat.Mb(ActivationBytes)}";
        return text;
    }
}
