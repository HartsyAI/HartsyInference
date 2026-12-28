using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Core.Backends;

/// <summary>One device-memory reading: the driver's free and total bytes, the stream-ordered pool's reserved and handed-out
/// bytes, and the bytes the residency cache holds for weights (with their cached casts) and for activations. A figure the
/// backend cannot report is -1.</summary>
public readonly record struct DeviceMemoryUsage(long FreeBytes, long TotalBytes, long PoolReservedBytes, long PoolUsedBytes,
    long WeightBytes, long ActivationBytes)
{
    /// <summary>Part of WeightBytes held in converted weight copies. Negative when unavailable.</summary>
    public long WeightCastBytes { get; init; } = -1;

    /// <summary>Bytes the stream-ordered pool holds but has not handed out: room an allocation takes without the driver. Zero when the
    /// backend does not report the pool.</summary>
    public long PoolIdleBytes => PoolReservedBytes < 0 || PoolUsedBytes < 0 ? 0 : Math.Max(0, PoolReservedBytes - PoolUsedBytes);

    /// <summary>Bytes a new allocation can take: the driver's free bytes plus <see cref="PoolIdleBytes"/>. Unlike the free bytes alone it
    /// does not shrink when an earlier call's buffers go back to a pool that keeps them. -1 when the backend reports no memory at all (no
    /// total, or a negative free figure).</summary>
    public long AvailableBytes => TotalBytes <= 0 || FreeBytes < 0 ? -1 : FreeBytes + PoolIdleBytes;

    /// <summary>The reading as a log fragment; a figure the backend does not report is left out.</summary>
    public string Describe()
    {
        string text = $"free {ByteFormat.Mb(FreeBytes)} of {ByteFormat.Mb(TotalBytes)}";
        if (PoolReservedBytes >= 0) text += $", pool reserved {ByteFormat.Mb(PoolReservedBytes)} (used {ByteFormat.Mb(PoolUsedBytes)})";
        if (WeightBytes >= 0) text += $", weights {ByteFormat.Mb(WeightBytes)}";
        if (WeightCastBytes > 0) text += $" (including {ByteFormat.Mb(WeightCastBytes)} casts)";
        if (ActivationBytes >= 0) text += $", activations {ByteFormat.Mb(ActivationBytes)}";
        return text;
    }
}
