namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>How many points each voxel of a Grog3D lattice keeps (<c>FPS_POINTS</c>, <c>MAX_POINTS_PER_VOXEL</c> and <c>FPS_MAX_GROUP</c> of <c>grog3d/config.py</c>): a voxel
/// holding more than <see cref="FpsPoints"/> points is first thinned to that many by farthest-point sampling, then every voxel keeps its <see cref="MaxPointsPerVoxel"/> most confident.</summary>
public sealed record Grog3DPackOptions
{
    /// <summary>Candidates the farthest-point sampling picks in a crowded voxel (<c>FPS_POINTS</c>).</summary>
    public int FpsPoints { get; init; } = 1024;

    /// <summary>Points kept per voxel after the confidence order (<c>MAX_POINTS_PER_VOXEL</c>).</summary>
    public int MaxPointsPerVoxel { get; init; } = 1024;

    /// <summary>A crowded voxel with more points than this is first thinned at random to this many, before the sampling (<c>FPS_MAX_GROUP</c>).</summary>
    public int FpsMaxGroup { get; init; } = 16384;

    /// <summary>The release values.</summary>
    public static Grog3DPackOptions Release { get; } = new();

    /// <summary>Throws when the sampling could not produce <see cref="FpsPoints"/> candidates from a crowded voxel.</summary>
    public void Validate()
    {
        if (FpsPoints <= 0 || MaxPointsPerVoxel <= 0 || FpsMaxGroup <= FpsPoints)
        {
            throw new ArgumentException("Pack limits must be positive and a crowded voxel's group must hold more points than the sampling takes.");
        }
    }
}
