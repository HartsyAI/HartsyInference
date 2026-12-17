using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;

namespace HartsyInference.ThreeD.Pipelines.Requests;

/// <summary>A reconstructed scene: the mesh in the first photo's camera frame (VGGT-Omega's units, x right, y down, z forward), and what it was built from.</summary>
/// <param name="Mesh">The repaired mesh, or the decoder's when repair was off.</param>
/// <param name="Raw">The decoder's mesh before repair; the same object as <paramref name="Mesh"/> when repair was off.</param>
/// <param name="Cube">The cube the scene's points fitted, in the same frame.</param>
/// <param name="Views">Photos used.</param>
/// <param name="ConfidentPoints">Pixels confident enough to place a point.</param>
/// <param name="GeometryCells">Occupied cells of the geometry lattice the flow sampled.</param>
public sealed record Grog3DResult(Mesh Mesh, Mesh Raw, PaddedCube Cube, int Views, int ConfidentPoints, int GeometryCells);
