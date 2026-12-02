namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One part of <see cref="HostMemoryEstimate"/>: the denoiser, the text encoder, the VAE, the runtime or the streaming staging.</summary>
/// <param name="Firm">Whether the owned bytes can refuse a run: a measured recipe declaration, not an allowance.</param>
public readonly record struct HostMemoryPart(string Name, long OwnedBytes, long MappedBytes, bool Firm = false);
