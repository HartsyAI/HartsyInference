using HartsyInference.Core.Backends;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>
/// Grog3D stage 2: the point-conditioned geometry flow (<c>geo_flow.pt</c>) samples a 32-channel latent per occupied cell of the 32³ lattice, which is then de-standardised with
/// <see cref="Grog3DRelease.ShapeLatentMean"/> and <see cref="Grog3DRelease.ShapeLatentStd"/>; the shape decoder turns it into a mesh (the same decoder stage as TRELLIS.2's). The sampling
/// loop is <see cref="Trellis2ShapeFlowStage"/>'s: the flow is read from disk for the request and released afterwards, and the scene's conditioning is built from the opened file
/// before the flow goes to the device.
/// </summary>
/// <remarks>The initial noise is the next draw of the scene's <see cref="TorchCompatibleNoise.Stream"/> (<c>torch.randn(N, C)</c> after the structure stage's draw).</remarks>
public sealed class Grog3DGeometryStage
{
    private readonly Func<CancellationToken, Trellis2FlowWeights> _open;
    private readonly string _label;
    private readonly float[] _mean, _std;
    private readonly int _resolution;

    /// <param name="flowPath"><c>geo_flow.pt</c>.</param>
    public Grog3DGeometryStage(string flowPath)
        : this(
            RequireFile(flowPath),
            token => Trellis2FlowWeights.LoadPickle(flowPath, Grog3DRelease.GeometryFlow, cancellationToken: token),
            Grog3DRelease.ShapeLatentMean.ToArray(),
            Grog3DRelease.ShapeLatentStd.ToArray(),
            Grog3DRelease.GeometryResolution)
    {
    }

    /// <summary>A stage over a flow of another size, which the tests run.</summary>
    internal Grog3DGeometryStage(string label, Func<CancellationToken, Trellis2FlowWeights> open, float[] mean, float[] std, int resolution)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(label);
        ArgumentNullException.ThrowIfNull(open);
        _label = label;
        _open = open;
        _mean = mean;
        _std = std;
        _resolution = resolution;
    }

    private static string RequireFile(string flowPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(flowPath);
        if (!File.Exists(flowPath))
            throw new FileNotFoundException($"Grog3D geometry flow not found: '{flowPath}'.", flowPath);
        return flowPath;
    }

    /// <summary>The shape latent over <paramref name="coords"/> (<c>[N * 4]</c> batch, x, y, z on the 32³ lattice), in the shape decoder's units.</summary>
    /// <param name="noise">The scene's noise stream, as the structure stage left it.</param>
    public SparseTensor Sample(
        IBackend backend, Grog3DSceneInput scene, int[] coords, TorchCompatibleNoise.Stream noise, FlowSamplerParams parameters, Action<int>? onStep = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(scene);
        ArgumentNullException.ThrowIfNull(coords);
        ArgumentNullException.ThrowIfNull(noise);
        if (coords.Length == 0 || coords.Length % 4 != 0)
            throw new ArgumentException($"Cells are [N, 4] values (batch, x, y, z); got {coords.Length}.", nameof(coords));
        cancellationToken.ThrowIfCancellationRequested();
        Trellis2DeviceMemory.ReleaseAll(backend, scene.Tokens, scene.CameraTokens);
        Grog3DFlowConditioning? conditioning = null;
        try
        {
            return Trellis2ShapeFlowStage.SampleFlow(
                backend,
                () => _open(cancellationToken),
                _label,
                coords,
                _resolution,
                noise.Randn,
                parameters,
                step =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    onStep?.Invoke(step);
                },
                _mean,
                _std,
                requireProjection: false,
                (flow, x, tModel, conditional) =>
                    flow.Forward(backend, x, coords, tModel, conditional ? conditioning!.Context : conditioning!.NullContext, null, conditioning.Residuals),
                weights => conditioning = Grog3DFlowConditioning.Create(backend, weights, scene, scene.GeometryPoints, coords, cancellationToken));
        }
        finally
        {
            conditioning?.Dispose();
        }
    }
}
