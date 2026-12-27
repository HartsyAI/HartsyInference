using System.Text.Json.Serialization;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.API;

/// <summary>Hartsy-specific fields carried by compatible requests under the optional hartsy object.</summary>
public sealed class HartsyRequestOptions
{
    /// <summary>Per-request placement and resource restrictions, subject to server policy.</summary>
    [JsonPropertyName("memory")]
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Chat only. Null lets the engine choose whether to retain CUDA weight conversions.</summary>
    [JsonPropertyName("cacheWeightCasts")]
    public bool? CacheWeightCasts { get; init; }
}
