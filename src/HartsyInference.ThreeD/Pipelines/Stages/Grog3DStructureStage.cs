using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>
/// Grog3D stage 1: the point-conditioned structure flow (<c>ss_flow.pt</c>) samples an <c>[1, 8, 16, 16, 16]</c> latent from the views' tokens, their camera tokens and the points of the
/// 16³ lattice, then <see cref="Trellis2StructureDecoder"/> (the TRELLIS.2 decoder checkpoint) turns it into occupied cells of the geometry flow's 32³ lattice. The flow is read from
/// disk for the request and released afterwards; the scene's conditioning is computed before it goes to the device and does not depend on the step. The loop is
/// <see cref="Trellis2StructureFlowRunner"/>'s, as for TRELLIS.2 and Pixal3D.
/// </summary>
/// <remarks>The initial noise is the scene's <see cref="Grog3DSceneNoise.Structure"/> draw, the engine's port of <c>torch.randn</c> after <c>torch.manual_seed</c>: the same seed gives
/// upstream's noise, and asking again gives the same noise.</remarks>
public sealed class Grog3DStructureStage : IDisposable
{
    private readonly string _flowPath;
    private readonly Trellis2FlowConfig _config;
    private readonly Trellis2StructureDecoder _decoder;

    private Grog3DStructureStage(string flowPath, Trellis2FlowConfig config, Trellis2StructureDecoder decoder)
    {
        _flowPath = flowPath;
        _config = config;
        _decoder = decoder;
    }

    /// <summary>Opens the decoder checkpoint now and records the flow checkpoint, which is loaded per request.</summary>
    public static Grog3DStructureStage Load(string flowPath, string decoderPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(flowPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(decoderPath);
        if (!File.Exists(flowPath))
            throw new FileNotFoundException($"Grog3D structure flow not found: '{flowPath}'.", flowPath);
        return new Grog3DStructureStage(flowPath, Grog3DRelease.StructureFlow, Trellis2StructureDecoder.Load(decoderPath));
    }

    /// <summary>A stage over a flow file of another architecture, which the tests run through the real decoder.</summary>
    internal static Grog3DStructureStage Load(string flowPath, Trellis2FlowConfig config, string decoderPath) =>
        new(flowPath, config, Trellis2StructureDecoder.Load(decoderPath));

    /// <summary>The occupied cells of the geometry lattice, <c>[N * 4]</c> as batch, x, y, z.</summary>
    /// <param name="noise">The scene's noise.</param>
    /// <param name="onLatent">Receives the sampled <c>[1, 8, 16, 16, 16]</c> latent before the decoder reads it (the caller must not keep or dispose it): the place to save or compare the structure.</param>
    /// <exception cref="HartsyInference.Core.Exceptions.HartsyInferenceException">The sampled structure is empty.</exception>
    public int[] Sample(
        IBackend backend, Grog3DSceneInput scene, Grog3DSceneNoise noise, FlowSamplerParams parameters, Action<int>? onStep = null,
        CancellationToken cancellationToken = default, Action<Tensor>? onLatent = null)
    {
        using Tensor latent = SampleLatent(backend, () => Trellis2FlowWeights.LoadPickle(_flowPath, _config, cancellationToken: cancellationToken),
            scene, noise, parameters, onStep, cancellationToken);
        onLatent?.Invoke(latent);
        return _decoder.Decode(backend, latent, Grog3DRelease.GeometryResolution);
    }

    /// <summary>The sampled latent of the structure flow opened by <paramref name="open"/>; the caller owns it. Separate from <see cref="Sample"/> so the loop can run on a flow of
    /// another size, which the tests do.</summary>
    internal static Tensor SampleLatent(
        IBackend backend, Func<Trellis2FlowWeights> open, Grog3DSceneInput scene, Grog3DSceneNoise noise, FlowSamplerParams parameters, Action<int>? onStep,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(scene);
        ArgumentNullException.ThrowIfNull(noise);
        cancellationToken.ThrowIfCancellationRequested();
        Trellis2DeviceMemory.ReleaseAll(backend, scene.Tokens, scene.CameraTokens);
        return Trellis2StructureFlowRunner.SampleLatent(
            backend,
            open,
            weights =>
            {
                Grog3DFlowConditioning conditioning = Grog3DFlowConditioning.Create(backend, weights, scene, scene.StructurePoints, coords: null, cancellationToken);
                return ((flow, x, tModel, conditional) =>
                    flow.Forward(backend, x, tModel, conditional ? conditioning.Context : conditioning.NullContext, null, conditioning.Residuals), conditioning);
            },
            config => noise.Structure(Trellis2StructureFlowRunner.NoiseShape(config)),
            parameters,
            step =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                onStep?.Invoke(step);
            });
    }

    public void Dispose() => _decoder.Dispose();
}
