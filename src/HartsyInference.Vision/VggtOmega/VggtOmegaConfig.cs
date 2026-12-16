namespace HartsyInference.Vision.VggtOmega;

/// <summary>The shape of a VGGT-Omega network: the released 1.14 B model, or a small one with the same structure for tests.
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence (see docs/Research/GROG3D_ARCHITECTURE.md); this code is for research use, not for a hosted service.</para></summary>
public sealed record VggtOmegaConfig
{
    /// <summary>The patch size of every view (16).</summary>
    public int PatchSize { get; init; } = 16;

    /// <summary>The token width of the patch-embedding ViT and the aggregator; the heads read twice this (the frame and inter-frame tokens side by side).</summary>
    public int Dim { get; init; } = 1024;

    /// <summary>Frame blocks and inter-frame blocks, each (24 of both).</summary>
    public int Depth { get; init; } = 24;

    /// <summary>Blocks of the patch-embedding ViT (24).</summary>
    public int VitDepth { get; init; } = 24;

    /// <summary>Attention heads of the ViT and the aggregator blocks; the head width is <c>Dim / Heads</c> (64).</summary>
    public int Heads { get; init; } = 16;

    /// <summary>Register tokens each view gets next to its camera token (16).</summary>
    public int Registers { get; init; } = 16;

    /// <summary>Inter-frame blocks in which only the camera and register tokens of the views attend to each other (2, 6, 9, 14, 20).</summary>
    public IReadOnlyList<int> RegisterBlocks { get; init; } = [2, 6, 9, 14, 20];

    /// <summary>The blocks whose outputs the heads read (4, 11, 17, 23).</summary>
    public IReadOnlyList<int> Taps { get; init; } = [4, 11, 17, 23];

    /// <summary>The storage tokens of the patch-embedding ViT (4).</summary>
    public int StorageTokens { get; init; } = 4;

    /// <summary>LayerNorm epsilon of every block and norm (1e-5).</summary>
    public float Eps { get; init; } = 1e-5f;

    /// <summary>Attention heads of the camera head's blocks (16 over 2 * Dim).</summary>
    public int CameraHeads { get; init; } = 16;

    /// <summary>Blocks of the camera head's trunk (4).</summary>
    public int CameraDepth { get; init; } = 4;

    /// <summary>Channels the dense head's fusion blocks work in (256).</summary>
    public int Features { get; init; } = 256;

    /// <summary>Channels of the dense head's four pyramid levels (256, 512, 1024, 1024).</summary>
    public IReadOnlyList<int> DenseChannels { get; init; } = [256, 512, 1024, 1024];

    /// <summary>Camera and register tokens in front of a view's patches.</summary>
    public int PatchStart => 1 + Registers;

    /// <summary>The released <c>vggt_omega_1b_512.pt</c>.</summary>
    public static VggtOmegaConfig Release { get; } = new();
}
