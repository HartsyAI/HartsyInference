using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>What Grog3D's flows read about a scene: the DINOv3 tokens of every view, each view's VGGT-Omega camera token, and the scene's points packed per voxel of each flow's lattice.
/// The caller owns the tensors and keeps them alive through the stages.</summary>
/// <param name="Tokens"><c>[views, tokens, 1024]</c>: the final-layer-normed DINOv3 tokens of every photo (class token, registers, patches).</param>
/// <param name="CameraTokens"><c>[views, 2048]</c>: the camera token of each view (<see cref="HartsyInference.Vision.VggtOmega.VggtOmegaTokens.CameraTokens"/>).</param>
/// <param name="StructurePoints">The points packed per voxel of the 16³ lattice of the structure flow.</param>
/// <param name="GeometryPoints">The points packed per voxel of the 32³ lattice of the geometry flow.</param>
public sealed record Grog3DSceneInput(Tensor Tokens, Tensor CameraTokens, Grog3DPackedPoints StructurePoints, Grog3DPackedPoints GeometryPoints);
