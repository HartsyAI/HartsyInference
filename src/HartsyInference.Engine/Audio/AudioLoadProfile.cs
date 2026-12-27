using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>The header-derived allocations an audio runner can verify. Mapped pages are separate from
/// private allocations. The decode state belongs to one request and must be reacquired on a warm hit.</summary>
internal sealed record AudioLoadProfile(long MappedBytes, long MaterializedBytes, long DeviceWeightBytes, long DecodeCacheBytes)
{
    /// <summary>Private file buffer overlapping the initializers during a cold load only.</summary>
    internal long SourceBufferBytes { get; init; }

    internal long ColdPrivateBytes => checked(SourceBufferBytes + MaterializedBytes);

    internal long DevicePeakBytes => checked(DeviceWeightBytes + DecodeCacheBytes);

    internal long RequiredHostBytes(bool cached) => checked((cached ? 0 : ColdPrivateBytes) + DecodeCacheBytes);

    internal void AddHostClaims(List<MemoryClaim> claims, bool cached, long? room, long? commit)
    {
        long required = RequiredHostBytes(cached);
        claims.Add(new MemoryClaim("host", required, room));
        if (commit.HasValue) claims.Add(new MemoryClaim("commit", required, commit));
    }
}
