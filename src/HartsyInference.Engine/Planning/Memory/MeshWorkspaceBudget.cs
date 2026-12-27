namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Minimum private bytes during shape generation. RequiredBytes includes any cold weight
/// copies. Compare it to the same free RAM and commit readings as the host load forecast.</summary>
public sealed record MeshWorkspaceBudget(int GridResolution, bool CheckpointDefault, int FieldAxis,
    long DecodeBytes, long SurfaceBytes, long RequiredBytes)
{
    /// <summary>Only the mandatory scalar grid is priced. A zero load minimum then means
    /// no verified weight requirement is available for this layout.</summary>
    public bool FieldOnly { get; init; }

    /// <summary>The phases reuse memory. Their workspaces do not add.</summary>
    public long WorkspaceBytes => Math.Max(DecodeBytes, SurfaceBytes);

    /// <summary>The phase with the largest known workspace.</summary>
    public string Phase => DecodeBytes >= SurfaceBytes ? "mesh decode" : "mesh extraction";
}
