namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Known storage for a sequential mesh conditioner. The first mapping and weight copies
/// close before the VAE opens. The image features survive that transition.</summary>
/// <param name="FeatureBytes">Private features carried from the first encoder into the VAE.</param>
/// <param name="VaeMappedBytes">File backing of the VAE checkpoint only.</param>
/// <param name="VaeWorkspaceBytes">Private VAE minimum, including the retained features.</param>
/// <param name="RequiredBytes">Larger private minimum for the two stages.</param>
/// <param name="PhysicalBytes">Largest physical minimum including file-backed pages charged under this policy.</param>
/// <param name="Phase">Phase with the largest known physical minimum.</param>
/// <param name="CommitPhase">Phase with the largest known private minimum.</param>
public sealed record ConditioningWorkspaceBudget(long FeatureBytes, long VaeMappedBytes, long VaeWorkspaceBytes, long RequiredBytes,
    long PhysicalBytes, string Phase, string CommitPhase)
{
    /// <summary>Private bytes during the first encoder's forward pass, beyond the weight copies.</summary>
    public long EncoderWorkspaceBytes { get; init; }
}
