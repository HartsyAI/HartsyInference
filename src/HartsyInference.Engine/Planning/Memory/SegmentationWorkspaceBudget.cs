namespace HartsyInference.Engine.Planning.Memory;

/// <summary>CPU segmentation head allocation minimum for PointCount surface points.
/// RequiredBytes includes the private weight copies on a cold load only.</summary>
public sealed record SegmentationWorkspaceBudget(int PointCount, long WorkspaceBytes, long RequiredBytes);
