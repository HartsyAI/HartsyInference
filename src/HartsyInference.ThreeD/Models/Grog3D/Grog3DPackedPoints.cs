namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The points a Grog3D flow reads: <see cref="Features"/> (<c>[P, 31]</c>: RGB, bounded confidence, position and its sinusoids) grouped by voxel in flat x-major order, with
/// <see cref="Lengths"/> (<c>[R³]</c>) points per voxel.</summary>
public sealed record Grog3DPackedPoints(float[] Features, int[] Lengths);
