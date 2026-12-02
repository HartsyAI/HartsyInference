namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One part of <see cref="HostMemoryEstimate"/>: the denoiser, the text encoder, the VAE, the runtime or the streaming staging.</summary>
public readonly record struct HostMemoryPart(string Name, long OwnedBytes, long MappedBytes);
