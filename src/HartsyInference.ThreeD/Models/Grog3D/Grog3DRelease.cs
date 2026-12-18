using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The released Grog3D recipe that is not in the checkpoints (<c>grog3d/config.py</c> at 0522624e): the sampling schedules of the three flows, the shape latent's
/// normalisation, and the numbers the point side and the cube are built with. Changing one changes what the model sees, not only a default.</summary>
public static class Grog3DRelease
{
    /// <summary>Raw VGGT-Omega confidence above which a pixel is a point (<c>CONF_THRESHOLD</c>).</summary>
    public const float ConfidenceThreshold = 2.0f;

    /// <summary>Padding of the scene cube per side, as a share of the side (<c>PAD_FRAC</c>).</summary>
    public const double CubePadding = 0.02;

    /// <summary>How many points a voxel keeps (<c>FPS_POINTS</c>, <c>MAX_POINTS_PER_VOXEL</c> and <c>FPS_MAX_GROUP</c>): a voxel holding more than 1024 points is thinned to that many by
    /// farthest-point sampling (after a random cut to 16384), then every voxel keeps its 1024 most confident.</summary>
    public static VoxelSelectOptions PointSelection { get; } = new() { FpsPoints = 1024, MaxPointsPerVoxel = 1024, FpsMaxGroup = 16384 };

    /// <summary>The lattice of the sparse structure flow (<c>SS_MODEL.resolution</c>) and its latent channels.</summary>
    public const int StructureResolution = 16, StructureLatentChannels = 8;

    /// <summary>The lattice of the geometry flow (<c>GEO_MODEL.resolution</c>) and its latent channels.</summary>
    public const int GeometryResolution = 32, GeometryLatentChannels = 32;

    /// <summary>The grid the structure decoder fills (64³) before it is pooled to <see cref="GeometryResolution"/>.</summary>
    public const int DecodedStructureResolution = 64;

    /// <summary>The resolution the shape decoder meshes at (<c>GEOMETRY_RESOLUTION</c>).</summary>
    public const int MeshResolution = 512;

    /// <summary>The face count the textured mesh is simplified to before it is unwrapped and baked (<c>BAKE_FACES</c>).</summary>
    public const int BakeFaces = 400_000;

    /// <summary>The atlas edge in texels (<c>TEXTURE_SIZE</c>).</summary>
    public const int TextureSize = 2048;

    /// <summary>The face count the repaired mesh is simplified to (upstream <c>POSTPROCESS_FACES</c>).</summary>
    public const int TargetFaces = 1_000_000;

    /// <summary>The trunk both geometry flows share (<c>_TRUNK</c>): 30 blocks of width 1536 over 12 heads, MLP ratio 5.3334 (hidden width 8192), DINOv3 tokens of 1024 channels,
    /// the point branch and camera embedding of <see cref="Trellis2PointConditioningConfig.Release"/>. The checkpoints carry no config, so the released values live here; each
    /// file is checked against them tensor by tensor on load.</summary>
    private static Trellis2FlowConfig Flow(bool dense, int resolution, int channels) => new()
    {
        Dense = dense, Resolution = resolution, InChannels = channels, OutChannels = channels, ModelChannels = 1536, CondChannels = 1024, NumBlocks = 30, NumHeads = 12,
        MlpRatio = 5.3334, PointConditioning = Trellis2PointConditioningConfig.Release,
    };

    /// <summary>The architecture of <c>ss_flow.pt</c> (<c>SS_MODEL</c>): a dense flow over the 16³ lattice of 8-channel latents.</summary>
    public static Trellis2FlowConfig StructureFlow { get; } = Flow(true, StructureResolution, StructureLatentChannels);

    /// <summary>The architecture of <c>geo_flow.pt</c> (<c>GEO_MODEL</c>): a sparse flow over the 32³ lattice of 32-channel latents.</summary>
    public static Trellis2FlowConfig GeometryFlow { get; } = Flow(false, GeometryResolution, GeometryLatentChannels);

    /// <summary>The architecture of <c>tex_flow.pt</c> (<c>TEX_MODEL</c>): the geometry flow's trunk with 64 input channels (the 32-channel noisy PBR latent and the 32-channel shape
    /// latent it reads as <c>concat_cond</c>); the velocity it predicts has 32.</summary>
    public static Trellis2FlowConfig TextureFlow { get; } = Flow(false, GeometryResolution, GeometryLatentChannels) with { InChannels = 2 * GeometryLatentChannels };

    /// <summary>Sampling of the sparse structure flow (<c>SS_SAMPLER</c>).</summary>
    public static FlowSamplerParams StructureSampler { get; } = new()
    {
        Steps = 12, GuidanceStrength = 7.5f, GuidanceRescale = 0.7f, IntervalLow = 0.6, IntervalHigh = 1.0, RescaleT = 5.0,
    };

    /// <summary>Sampling of the geometry flow (<c>GEO_SAMPLER</c>).</summary>
    public static FlowSamplerParams GeometrySampler { get; } = new()
    {
        Steps = 12, GuidanceStrength = 7.5f, GuidanceRescale = 0.5f, IntervalLow = 0.6, IntervalHigh = 1.0, RescaleT = 3.0,
    };

    /// <summary>Sampling of the texture flow (<c>TEX_SAMPLER</c>).</summary>
    public static FlowSamplerParams TextureSampler { get; } = new()
    {
        Steps = 12, GuidanceStrength = 3.0f, GuidanceRescale = 0.0f, IntervalLow = 0.6, IntervalHigh = 0.9, RescaleT = 3.0,
    };

    /// <summary>Mean of the PBR latent the texture flow samples in standardised form (<c>PBR_MEAN</c>).</summary>
    public static ReadOnlySpan<float> PbrLatentMean => new float[]
    {
        3.501659f, 2.212398f, 2.226094f, 0.251093f, -0.026248f, -0.687364f, 0.439898f, -0.928075f,
        0.029398f, -0.339596f, -0.869527f, 1.038479f, -0.972385f, 0.126042f, -1.129303f, 0.455149f,
        -1.209521f, 2.069067f, 0.544735f, 2.569128f, -0.323407f, 2.293f, -1.925608f, -1.217717f,
        1.213905f, 0.971588f, -0.023631f, 0.10675f, 2.021786f, 0.250524f, -0.662387f, -0.768862f,
    };

    /// <summary>Standard deviation of the PBR latent (<c>PBR_STD</c>).</summary>
    public static ReadOnlySpan<float> PbrLatentStd => new float[]
    {
        2.665652f, 2.743913f, 2.765121f, 2.595319f, 3.037293f, 2.291316f, 2.144656f, 2.911822f,
        2.969419f, 2.501689f, 2.154811f, 3.163343f, 2.621215f, 2.381943f, 3.186697f, 3.021588f,
        2.295916f, 3.234985f, 3.233086f, 2.26014f, 2.874801f, 2.810596f, 3.29272f, 2.674999f,
        2.680878f, 2.372054f, 2.451546f, 2.353556f, 2.995195f, 2.379849f, 2.786195f, 2.77519f,
    };

    /// <summary>Mean of the shape latent the geometry flow samples in standardised form (<c>SLAT_MEAN</c>).</summary>
    public static ReadOnlySpan<float> ShapeLatentMean => new float[]
    {
        0.781296f, 0.018091f, -0.495192f, -0.558457f, 1.06053f, 0.093252f, 1.518149f, -0.933218f, -0.732996f, 2.604095f, -0.118341f, -2.143904f, 0.495076f, -2.179512f,
        -2.130751f, -0.996944f, 0.261421f, -2.217463f, 1.260067f, -0.150213f, 3.790713f, 1.481266f, -1.046058f, -1.523667f, -0.059621f, 2.22078f, 1.621212f, 0.87723f,
        0.567247f, -3.175944f, -3.186688f, 1.578665f,
    };

    /// <summary>Standard deviation of the shape latent (<c>SLAT_STD</c>).</summary>
    public static ReadOnlySpan<float> ShapeLatentStd => new float[]
    {
        5.972266f, 4.706852f, 5.44501f, 5.209927f, 5.32022f, 4.547237f, 5.020802f, 5.444004f, 5.226681f, 5.683095f, 4.831436f, 5.286469f, 5.652043f, 5.367606f, 5.525084f,
        4.730578f, 4.805265f, 5.124013f, 5.530808f, 5.619001f, 5.10393f, 5.41767f, 5.269677f, 5.547194f, 5.634698f, 5.235274f, 6.110351f, 5.511298f, 6.237273f, 4.879207f,
        5.347008f, 5.405691f,
    };
}
