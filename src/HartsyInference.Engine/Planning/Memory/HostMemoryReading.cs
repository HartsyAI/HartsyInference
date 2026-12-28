using HartsyInference.Core.Memory.Host;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The machine's host memory as one reading: its RAM, what is free now, the commit it can grant without growing its page file,
/// and what this process holds page-locked. Any machine figure is null where the platform does not say.</summary>
internal readonly record struct HostMemoryReading(long? TotalBytes, long? AvailableBytes, long? AvailableCommitBytes, long PinnedBytes = 0)
{
    /// <summary>Linux anonymous allocation room, including file pages the cgroup can reclaim.</summary>
    internal long? AnonymousRoomBytes { get; init; }

    /// <summary>Do not count reclaimable pages twice when streamed weights remain backed by their original files.</summary>
    internal long? LoadRoom(bool allowStorage) => allowStorage ? AnonymousRoomBytes ?? AvailableBytes : AvailableBytes;

    /// <summary>The live reading from <see cref="HostMemoryInfo"/> and <see cref="PinnedHostMemory"/>.</summary>
    public static HostMemoryReading Read() =>
        new(HostMemoryInfo.TotalBytes(), HostMemoryInfo.AvailableBytes(), HostMemoryInfo.AvailableCommitBytes(), PinnedHostMemory.Bytes)
        {
            AnonymousRoomBytes = HostMemoryInfo.AnonymousRoomBytes(),
        };
}
