using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Stages;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The two initial noises of one scene, as upstream draws them from one <c>torch.manual_seed(seed)</c> stream: the structure latent first (<c>torch.randn(1, C, R, R, R)</c>), then the
/// geometry latent (<c>torch.randn(N, C)</c>) from the same stream. Each is the same whenever it is asked for: the geometry draw skips the structure draw's values on a stream of its own, so a
/// cancelled or failed stage, a retry, or running the geometry stage alone never shifts the other draw.</summary>
public sealed class Grog3DSceneNoise
{
    private readonly long _seed;

    /// <param name="seed">The scene's seed.</param>
    /// <param name="structureShape">Shape of the structure draw, which the geometry draw follows; null for the release's <c>[1, 8, 16, 16, 16]</c>.</param>
    public Grog3DSceneNoise(long seed, TensorShape? structureShape = null)
    {
        _seed = seed;
        StructureShape = structureShape ?? Trellis2StructureFlowRunner.NoiseShape(Grog3DRelease.StructureFlow);
    }

    /// <summary>Shape of the structure draw.</summary>
    public TensorShape StructureShape { get; }

    /// <summary>The structure latent's noise; the caller disposes it.</summary>
    /// <exception cref="ArgumentException"><paramref name="shape"/> is not <see cref="StructureShape"/>: the geometry draw would no longer follow upstream's.</exception>
    public Tensor Structure(TensorShape shape)
    {
        RequireStructureShape(shape);
        return new TorchCompatibleNoise.Stream(_seed).Randn(shape);
    }

    /// <summary>The geometry latent's noise of <paramref name="shape"/> (<c>[N, C]</c>): the draw that follows the structure draw on the scene's stream; the caller disposes it.</summary>
    public Tensor Geometry(TensorShape shape)
    {
        TorchCompatibleNoise.Stream stream = new(_seed);
        stream.Randn(StructureShape).Dispose();
        return stream.Randn(shape);
    }

    private void RequireStructureShape(TensorShape shape)
    {
        if (shape != StructureShape)
            throw new ArgumentException($"The structure noise is {StructureShape}; the flow asked for {shape}.", nameof(shape));
    }
}
