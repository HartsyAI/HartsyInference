namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>What Grog3D adds to a TRELLIS.2 flow transformer (<c>grog3d.config</c>, the release model args): a per-view camera embedding that offsets each view's DINOv3 tokens, and a
/// per-voxel point branch, a Perceiver over the VGGT-Omega points of each voxel whose output goes through small adapters into the tokens before the first blocks.</summary>
public sealed record Grog3DConditioningConfig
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

    /// <summary>Width of a VGGT-Omega camera token (<c>camera_token_channels</c>): twice its model width.</summary>
    public int CameraChannels { get; init; } = 2048;

    /// <summary>Hidden width of the camera embedding MLP (<c>camera_hidden_channels</c>).</summary>
    public int CameraHiddenChannels { get; init; } = 1024;

    /// <summary>Tokens at the front of each view's DINOv3 sequence that are not patches (<c>num_prefix_tokens</c>): the class token and four registers.</summary>
    public int NumPrefixTokens { get; init; } = 5;

    /// <summary>The released models' arguments.</summary>
    public static Grog3DConditioningConfig Release { get; } = new();

    /// <summary>Throws when the dimensions cannot be realised.</summary>
    public void Validate()
    {
        if (PointChannels <= 0 || PointHeads <= 0 || PointChannels % PointHeads != 0 || PerceiverBlocks <= 0 || QueryFrequencies <= 0 || ResidualBlocks <= 0
            || ConditioningWidth <= 0 || AdapterRank <= 0 || CameraChannels <= 0 || CameraHiddenChannels <= 0 || NumPrefixTokens < 0)
        {
            throw new ArgumentException("Grog3D conditioning dimensions must be positive and the point width must divide over its heads.");
        }
    }
}
