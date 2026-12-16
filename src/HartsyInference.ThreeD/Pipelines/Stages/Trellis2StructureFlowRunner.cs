using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>The model call of a structure flow: the velocity at <paramref name="x"/> for the conditional or the null branch.</summary>
internal delegate Tensor StructureFlowForward(Trellis2SparseStructureFlow flow, Tensor x, float tModel, bool conditional);

/// <summary>The sampling loop every dense structure-flow stage shares (TRELLIS.2, Pixal3D, Grog3D): open the flow, let the stage prepare what its model call reads, build the noise for the
/// flow's latent, sample with the flow's weights on the device only for the loop, and return the latent. What differs between the models is the opener, the preparation (the checks, the
/// scene's conditioning) and the model call, which the caller passes in.</summary>
internal static class Trellis2StructureFlowRunner
{
    /// <summary>The noise shape of a structure flow, <c>[1, InChannels, R, R, R]</c>.</summary>
    internal static TensorShape NoiseShape(Trellis2FlowConfig config) => new([1L, config.InChannels, config.Resolution, config.Resolution, config.Resolution]);

    /// <summary>Samples a structure latent (<c>[1, C, R, R, R]</c>); the caller owns it. The flow weights are disposed with the call.</summary>
    /// <param name="open">Opens the flow's weights (a safetensors with its sidecar, or a <c>.pt</c> with its architecture in code).</param>
    /// <param name="prepare">Called with the opened weights before the flow goes to the device: checks the checkpoint is the stage's kind and builds whatever the model call reads
    /// (the conditioning of a point flow reads its weights from the same file); the returned owner is disposed after the sampling.</param>
    /// <param name="createNoise">The initial noise for the flow's configuration.</param>
    internal static Tensor SampleLatent(
        IBackend backend,
        Func<Trellis2FlowWeights> open,
        Func<Trellis2FlowWeights, (StructureFlowForward Forward, IDisposable? Owner)> prepare,
        Func<Trellis2FlowConfig, Tensor> createNoise,
        FlowSamplerParams parameters,
        Action<int>? onStep)
    {
        ArgumentNullException.ThrowIfNull(backend);
        using Trellis2FlowWeights weights = open();
        (StructureFlowForward forward, IDisposable? owner) = prepare(weights);
        using (owner)
        {
            using Trellis2SparseStructureFlow flow = new(weights);
            using Tensor noise = createNoise(flow.Config);
            backend.PreloadWeights(flow.EnumerateWeights());
            try
            {
                return RectifiedFlowSampler.Sample(backend, noise, parameters, (x, tModel, conditional) => forward(flow, x, tModel, conditional), onStep);
            }
            finally
            {
                backend.Sync();
                backend.FreeWeights(flow.EnumerateWeights());
            }
        }
    }
}
