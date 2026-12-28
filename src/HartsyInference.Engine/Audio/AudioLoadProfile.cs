using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>The header-derived allocations an audio runner can verify. Mapped pages are separate from
/// private allocations. The decode state belongs to one request and must be reacquired on a warm hit.</summary>
internal sealed record AudioLoadProfile(long MappedBytes, long MaterializedBytes, long DeviceWeightBytes, long DecodeCacheBytes)
{
    /// <summary>Private file buffer overlapping the initializers during a cold load only.</summary>
    internal long SourceBufferBytes { get; init; }

    /// <summary>Private scratch released before synthesis. The voice is requested after the runner is ready.</summary>
    internal long LoadScratchBytes { get; init; }
    internal long VoiceBytes { get; init; }

    /// <summary>CPU working storage held during inference, projected anew for each request.</summary>
    internal long ForwardWorkspaceBytes { get; init; }

    /// <summary>Headroom for histories when device operations begin. Fill already materializes their host
    /// storage at open on CPU, CUDA and Vulkan, so the host workspace includes it independently.</summary>
    internal long DeviceHistoryReserveBytes { get; init; }

    /// <summary>Persistent F32 keys and values per stream, allocated only when the first frame starts.</summary>
    internal long FirstFrameCacheBytes { get; init; }

    internal long ColdPrivateBytes => checked(SourceBufferBytes + MaterializedBytes);

    internal long DevicePeakBytes => checked(DeviceWeightBytes + DecodeCacheBytes + DeviceHistoryReserveBytes);

    /// <summary>Whisper uses resident CUDA caches. Their full size stays in DevicePeakBytes on the
    /// original profile, while the host still needs cold conversions. Keep other backends conservative.</summary>
    internal AudioLoadProfile TranscriptionHost(bool cuda) => cuda ? this with { DecodeCacheBytes = 0 } : this;

    internal long RequiredHostBytes(bool cached)
    {
        long run = checked(VoiceBytes + DecodeCacheBytes + ForwardWorkspaceBytes);
        return cached ? run : checked(ColdPrivateBytes + Math.Max(LoadScratchBytes, run));
    }

    internal void AddHostClaims(List<MemoryClaim> claims, bool cached, long? room, long? commit)
    {
        long required = RequiredHostBytes(cached);
        claims.Add(new MemoryClaim("host", required, room));
        if (commit.HasValue) claims.Add(new MemoryClaim("commit", required, commit));
    }
}
