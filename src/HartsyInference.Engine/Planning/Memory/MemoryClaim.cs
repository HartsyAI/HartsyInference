namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Incremental bytes needed on a physical resource, against a fresh free reading net of headroom.</summary>
internal readonly record struct MemoryClaim(string Resource, long RequiredBytes, long? AvailableBytes);
