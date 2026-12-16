using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>
/// Grog3D stage 1: the point-conditioned structure flow (<c>ss_flow.pt</c>) samples an <c>[1, 8, 16, 16, 16]</c> latent from the views' tokens, their camera tokens and the points of the
/// 16³ lattice, then <see cref="Trellis2StructureDecoder"/> (the TRELLIS.2 decoder checkpoint) turns it into occupied cells of the geometry flow's 32³ lattice. The flow is read from
/// disk for the request and released afterwards; the scene's conditioning is computed before it loads and does not depend on the step.
/// </summary>
/// <remarks>The initial noise comes from <see cref="SeedGenerator"/>, not from torch's generator: a seed gives a repeatable run here, not upstream's noise.</remarks>
public sealed class Grog3DStructureStage : IDisposable
{
    private readonly string _flowPath;
    private readonly Trellis2StructureDecoder _decoder;

    private Grog3DStructureStage(string flowPath, Trellis2StructureDecoder decoder)
    {
        _flowPath = flowPath;
        _decoder = decoder;
    }

    /// <summary>Opens the decoder checkpoint now and records the flow checkpoint, which is loaded per request.</summary>
    public static Grog3DStructureStage Load(string flowPath, string decoderPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(flowPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(decoderPath);
        if (!File.Exists(flowPath))
            throw new FileNotFoundException($"Grog3D structure flow not found: '{flowPath}'.", flowPath);
        return new Grog3DStructureStage(flowPath, Trellis2StructureDecoder.Load(decoderPath));
    }

    /// <summary>The occupied cells of the geometry lattice, <c>[N * 4]</c> as batch, x, y, z.</summary>
    /// <exception cref="HartsyInference.Core.Exceptions.HartsyInferenceException">The sampled structure is empty.</exception>
    public int[] Sample(
        IBackend backend, Grog3DSceneInput scene, int seed, FlowSamplerParams parameters, Action<int>? onStep = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(scene);
        using Trellis2FlowWeights weights = Trellis2FlowWeights.LoadPickle(_flowPath, Grog3DRelease.StructureFlow);
        using Grog3DFlowConditioning conditioning = Grog3DFlowConditioning.Create(backend, weights, scene, scene.StructurePoints, coords: null, cancellationToken);
        using Trellis2SparseStructureFlow flow = new(weights);
        int r = flow.Config.Resolution;
        using Tensor noise = SeedGenerator.CreateNoise(new TensorShape([1L, flow.Config.InChannels, r, r, r]), seed);
        Tensor latent;
        backend.PreloadWeights(flow.EnumerateWeights());
        try
        {
            latent = RectifiedFlowSampler.Sample(
                backend,
                noise,
                parameters,
                (x, tModel, conditional) => flow.Forward(backend, x, tModel, conditional ? conditioning.Context : conditioning.NullContext, null, conditioning.Residuals),
                step =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    onStep?.Invoke(step);
                });
        }
        finally
        {
            backend.Sync();
            backend.FreeWeights(flow.EnumerateWeights());
        }

        using (latent)
            return _decoder.Decode(backend, latent, Grog3DRelease.GeometryResolution);
    }

    public void Dispose() => _decoder.Dispose();
}
