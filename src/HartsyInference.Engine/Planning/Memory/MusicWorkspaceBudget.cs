namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Known CPU allocations for plain text-to-music generation. Full forward peaks remain unknown.</summary>
/// <param name="Batch">Concurrent decoder rows, including classifier-free guidance.</param>
/// <param name="Capacity">Allocated positions per decoder row.</param>
/// <param name="WorkspaceBytes">Known private generation workspace without retained weights.</param>
/// <param name="RequiredBytes">Incremental RAM including uncached weights and any required mapping charge.</param>
/// <param name="Phase">Stage that requires these allocations.</param>
public sealed record MusicWorkspaceBudget(int Batch, int Capacity, long WorkspaceBytes, long RequiredBytes, string Phase)
{
    /// <summary>The preview used the recipe default for duration, guidance or both.</summary>
    public bool AssumedDefaults { get; init; }

    /// <summary>The matching runner is already resident. Its weights are reflected in free memory.</summary>
    public bool Cached { get; init; }
}
