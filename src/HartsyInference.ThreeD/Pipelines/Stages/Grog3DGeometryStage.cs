using HartsyInference.Core.Backends;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>
/// Grog3D stage 2: the point-conditioned geometry flow (<c>geo_flow.pt</c>) samples a 32-channel latent per occupied cell of the 32³ lattice, which is then de-standardised with
/// <see cref="Grog3DRelease.ShapeLatentMean"/> and <see cref="Grog3DRelease.ShapeLatentStd"/>; the shape decoder turns it into a mesh (the same decoder stage as TRELLIS.2's). The sampling
/// loop is <see cref="Trellis2ShapeFlowStage"/>'s: the flow is read from disk for the request and released afterwards.
/// </summary>
/// <remarks>The initial noise comes from <see cref="Diffusion.Utilities.SeedGenerator"/>, not from torch's generator.</remarks>
public sealed class Grog3DGeometryStage
{
    private readonly string _flowPath;

    /// <param name="flowPath"><c>geo_flow.pt</c>.</param>
    public Grog3DGeometryStage(string flowPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(flowPath);
        if (!File.Exists(flowPath))
            throw new FileNotFoundException($"Grog3D geometry flow not found: '{flowPath}'.", flowPath);
        _flowPath = flowPath;
    }

    /// <summary>The shape latent over <paramref name="coords"/> (<c>[N * 4]</c> batch, x, y, z on the 32³ lattice), in the shape decoder's units.</summary>
    public SparseTensor Sample(
        IBackend backend, Grog3DSceneInput scene, int[] coords, int seed, FlowSamplerParams parameters, Action<int>? onStep = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(scene);
        ArgumentNullException.ThrowIfNull(coords);
        Trellis2FlowWeights? opened = null;
        Grog3DFlowConditioning? conditioning = null;
        try
        {
            return Trellis2ShapeFlowStage.SampleFlow(
                backend,
                () => opened = Trellis2FlowWeights.LoadPickle(_flowPath, Grog3DRelease.GeometryFlow),
                _flowPath,
                coords,
                Grog3DRelease.GeometryResolution,
                seed,
                parameters,
                step =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    onStep?.Invoke(step);
                },
                Grog3DRelease.ShapeLatentMean,
                Grog3DRelease.ShapeLatentStd,
                requireProjection: false,
                (flow, x, tModel, conditional) =>
                {
                    conditioning ??= Grog3DFlowConditioning.Create(backend, opened!, scene, scene.GeometryPoints, coords, cancellationToken);
                    return flow.Forward(backend, x, coords, tModel, conditional ? conditioning.Context : conditioning.NullContext, null, conditioning.Residuals);
                });
        }
        finally
        {
            conditioning?.Dispose();
        }
    }
}
