using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>The header-derived allocations an audio runner can verify. Mapped pages are separate from
/// private allocations. The decode state belongs to one request and must be reacquired on a warm hit.</summary>
internal sealed record AudioLoadProfile(long MappedBytes, long MaterializedBytes, long DeviceWeightBytes, long DecodeCacheBytes)
{
    internal long DevicePeakBytes => checked(DeviceWeightBytes + DecodeCacheBytes);

    internal long RequiredHostBytes(bool cached) => checked((cached ? 0 : MaterializedBytes) + DecodeCacheBytes);

    internal void AddHostClaims(List<MemoryClaim> claims, bool cached, long? room, long? commit)
    {
        long required = RequiredHostBytes(cached);
        claims.Add(new MemoryClaim("host", required, room));
        if (commit.HasValue) claims.Add(new MemoryClaim("commit", required, commit));
    }
}
