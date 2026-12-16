namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>How many points <see cref="VoxelPointSelector"/> keeps per voxel: a voxel holding more than <see cref="FpsPoints"/> points is first thinned to that many by farthest-point
/// sampling, then every voxel keeps its <see cref="MaxPointsPerVoxel"/> most confident.</summary>
public sealed record VoxelSelectOptions
{
    /// <summary>Candidates the farthest-point sampling picks in a crowded voxel.</summary>
    public required int FpsPoints { get; init; }

    /// <summary>Points kept per voxel after the confidence order.</summary>
    public required int MaxPointsPerVoxel { get; init; }

    /// <summary>A crowded voxel with more points than this is first thinned at random to this many, before the sampling.</summary>
    public required int FpsMaxGroup { get; init; }

    /// <summary>Threads the farthest-point sampling of crowded voxels may use; -1 for as many as the machine has, 1 to run them one after the other. The result does not depend on it.</summary>
    public int MaxDegreeOfParallelism { get; init; } = -1;

    /// <summary>Throws when the sampling could not produce <see cref="FpsPoints"/> candidates from a crowded voxel.</summary>
    public void Validate()
    {
        if (FpsPoints <= 0 || MaxPointsPerVoxel <= 0 || FpsMaxGroup <= FpsPoints)
        {
            throw new ArgumentException("Selection limits must be positive and a crowded voxel's group must hold more points than the sampling takes.");
        }
    }
}
