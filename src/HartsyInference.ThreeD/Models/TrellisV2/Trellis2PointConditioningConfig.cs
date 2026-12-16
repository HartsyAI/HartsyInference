namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>What a multi-view, point-conditioned TRELLIS.2 flow adds to the transformer (the release's model args): a per-view camera embedding that offsets each view's DINOv3 tokens, and a
/// per-voxel point branch, a Perceiver over the points of each voxel whose output goes through small adapters into the tokens before the first blocks.
/// <para>Non-commercial: Grog3D, whose point-conditioned flow this is, is released under the FAIR Noncommercial Research License; a flow built on this type is for research use, not for a hosted service.</para></summary>
public sealed record Trellis2PointConditioningConfig
{
    /// <summary>Channels of one packed point: RGB (3), bounded confidence (1), position (3 plus 24 sinusoidal).</summary>
    public const int PointFeatureChannels = 31;

    /// <summary>Width of the Perceiver and of its voxel features (<c>point_channels</c>).</summary>
    public int PointChannels { get; init; } = 1024;

    /// <summary>Attention heads of the Perceiver (<c>point_heads</c>).</summary>
    public int PointHeads { get; init; } = 16;

    /// <summary>Cross-attention blocks of the Perceiver (<c>point_perceiver_blocks</c>).</summary>
    public int PerceiverBlocks { get; init; } = 4;

    /// <summary>Octaves of the voxel-centre query embedding (<c>point_query_frequencies</c>).</summary>
    public int QueryFrequencies { get; init; } = 16;

    /// <summary>Adapters, each added to the tokens before the block of its index (<c>point_residual_blocks</c>).</summary>
    public int ResidualBlocks { get; init; } = 1;

    /// <summary>First adapter width (<c>point_conditioning_width</c>).</summary>
    public int ConditioningWidth { get; init; } = 1024;

    /// <summary>Second adapter width (<c>point_adapter_rank</c>).</summary>
    public int AdapterRank { get; init; } = 1024;

    /// <summary>Width of a view's camera token (<c>camera_token_channels</c>): twice the width of the network that produces it.</summary>
    public int CameraChannels { get; init; } = 2048;

    /// <summary>Hidden width of the camera embedding MLP (<c>camera_hidden_channels</c>).</summary>
    public int CameraHiddenChannels { get; init; } = 1024;

    /// <summary>The released models' arguments.</summary>
    public static Trellis2PointConditioningConfig Release { get; } = new();

    /// <summary>Throws when the dimensions cannot be realised.</summary>
    public void Validate()
    {
        if (PointChannels <= 0 || PointHeads <= 0 || PointChannels % PointHeads != 0 || PerceiverBlocks <= 0 || QueryFrequencies <= 0 || ResidualBlocks <= 0
            || ConditioningWidth <= 0 || AdapterRank <= 0 || CameraChannels <= 0 || CameraHiddenChannels <= 0)
        {
            throw new ArgumentException("Point-conditioning dimensions must be positive and the point width must divide over its heads.");
        }
    }
}
