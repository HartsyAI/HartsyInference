using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>
/// Grog3D texture, stage 1: the point-conditioned texture flow (<c>tex_flow.pt</c>) samples a 32-channel PBR latent on the occupied cells of the mesh's shape latent, which it reads as 32
/// more input channels at every step (<c>concat_cond</c>), then de-standardises it with <see cref="Grog3DRelease.PbrLatentMean"/> and <see cref="Grog3DRelease.PbrLatentStd"/>; the PBR
/// decoder of the TRELLIS.2 texture path turns it into attributes. The loop is <see cref="Trellis2TextureFlowStage"/>'s: the flow is read from disk for the call and released afterwards,
/// and the conditioning is built from the opened file before the flow goes to the device.
/// </summary>
/// <remarks>The conditioning is not the geometry run's: the DINOv3 tokens are taken at 512 x 512 (the texture run's features were square) and the views' RGB points are packed over the cube of
/// the mesh's O-Voxel grid, not the scene's. The initial noise is <c>torch.randn(N, C)</c> from a generator of its own seeded with the run's seed, as upstream's <c>sample_piece</c> draws it.</remarks>
public sealed class Grog3DTextureStage
{
    private readonly Func<CancellationToken, Trellis2FlowWeights> _open;
    private readonly string _label;
    private readonly float[] _mean, _std;

    /// <param name="flowPath"><c>tex_flow.pt</c>.</param>
    public Grog3DTextureStage(string flowPath)
        : this(
            RequireFile(flowPath),
            token => Trellis2FlowWeights.LoadPickle(flowPath, Grog3DRelease.TextureFlow, cancellationToken: token),
            Grog3DRelease.PbrLatentMean.ToArray(),
            Grog3DRelease.PbrLatentStd.ToArray())
    {
    }

    /// <summary>A stage over a flow of another size, which the tests run.</summary>
    internal Grog3DTextureStage(string label, Func<CancellationToken, Trellis2FlowWeights> open, float[] mean, float[] std)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(label);
        ArgumentNullException.ThrowIfNull(open);
        if (mean.Length != std.Length || mean.Length == 0)
            throw new ArgumentException("The statistics of the latent are one mean and one standard deviation per channel.", nameof(mean));
        _label = label;
        _open = open;
        _mean = mean;
        _std = std;
    }

    private static string RequireFile(string flowPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(flowPath);
        if (!File.Exists(flowPath))
            throw new FileNotFoundException($"Grog3D texture flow not found: '{flowPath}'.", flowPath);
        return flowPath;
    }

    /// <summary>The PBR latent over the cells of <paramref name="shape"/>, in the PBR decoder's units.</summary>
    /// <param name="shape">The mesh's shape latent, already standardised (<see cref="Grog3DShapeConditionStage"/>); its cells are the flow's tokens.</param>
    /// <param name="squareTokens"><c>[views, tokens, 1024]</c>: DINOv3 tokens of the photos resized to 512 x 512.</param>
    /// <param name="cameraTokens"><c>[views, 2048]</c>: the geometry run's camera tokens.</param>
    /// <param name="points">The views' RGB points packed over the cube of the mesh's O-Voxel grid on the flow's lattice.</param>
    /// <param name="seed">Seeds the noise.</param>
    public SparseTensor Sample(
        IBackend backend, SparseTensor shape, Tensor squareTokens, Tensor cameraTokens, Grog3DPackedPoints points, long seed, FlowSamplerParams parameters, Action<int>? onStep = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(squareTokens);
        ArgumentNullException.ThrowIfNull(cameraTokens);
        ArgumentNullException.ThrowIfNull(points);
        if (shape.Count == 0 || shape.Coords.Length != shape.Count * 4)
            throw new ArgumentException($"The shape latent must hold one (batch, x, y, z) cell per row; got {shape.Coords.Length} values for {shape.Count} rows.", nameof(shape));
        cancellationToken.ThrowIfCancellationRequested();
        int channels = (int)(shape.Feats.Shape.ElementCount / shape.Count);
        Grog3DFlowConditioning? conditioning = null;
        try
        {
            return Trellis2TextureFlowStage.SampleFlow(
                backend,
                () => _open(cancellationToken),
                _label,
                shape,
                s => new TorchCompatibleNoise.Stream(seed).Randn(s),
                parameters,
                step =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    onStep?.Invoke(step);
                },
                new float[channels],
                Ones(channels),
                _mean,
                _std,
                requireProjection: false,
                [squareTokens, cameraTokens],
                (flow, x, shapeLatent, tModel, conditional) => flow.Forward(
                    backend, x, shapeLatent, shape.Coords, tModel, conditional ? conditioning!.Context : conditioning!.NullContext, null, conditioning.Residuals),
                weights => conditioning = Grog3DFlowConditioning.Create(backend, weights, squareTokens, cameraTokens, points, shape.Coords, cancellationToken));
        }
        finally
        {
            conditioning?.Dispose();
        }
    }

    private static float[] Ones(int count)
    {
        float[] ones = new float[count];
        Array.Fill(ones, 1f);
        return ones;
    }
}
