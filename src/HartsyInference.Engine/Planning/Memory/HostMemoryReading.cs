using HartsyInference.Core.Memory.Host;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The machine's host memory as one reading: its RAM, what is free now, and the commit it can grant without growing its
/// page file. Any figure is null where the platform does not say.</summary>
internal readonly record struct HostMemoryReading(long? TotalBytes, long? AvailableBytes, long? AvailableCommitBytes)
{
    /// <summary>The live reading from <see cref="HostMemoryInfo"/>.</summary>
    public static HostMemoryReading Read() =>
        new(HostMemoryInfo.TotalBytes(), HostMemoryInfo.AvailableBytes(), HostMemoryInfo.AvailableCommitBytes());
}
