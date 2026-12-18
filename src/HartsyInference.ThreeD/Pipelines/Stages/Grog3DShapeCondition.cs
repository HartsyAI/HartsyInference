using HartsyInference.Core.Sparse;
using HartsyInference.ThreeD.Geometry.Ops;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>What the texture flow reads of a mesh: its shape latent, standardised as the release's texture sampler expects, and the O-Voxel grid (and so the cube) it came from.</summary>
/// <param name="Latent">The standardised shape latent on the 32^3 lattice; owned by the caller.</param>
/// <param name="Grid">The mesh's O-Voxel grid at 512^3 in its prep cube.</param>
public sealed record Grog3DShapeCondition(SparseTensor Latent, OVoxelGrid Grid);
