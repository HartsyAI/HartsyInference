using System.Numerics;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The repair Grog3D applies to a decoded mesh in its normalised <c>[-0.5, 0.5]³</c> cube (<c>inference/postprocess.py</c>, <c>repair</c>, single cube): two hole fills,
/// a narrow-band dual-contouring remesh at the output voxel size, then twice (at three times the target and at the target) hole fill, simplify, duplicate-face removal, non-manifold
/// repair and small-component removal, and finally a hole fill and a unified orientation. Upstream runs it on CuMesh (CUDA); this runs the same sequence on the engine's mesh toolkit
/// (<see cref="MeshCleaner"/>, <see cref="NarrowBandRemesher"/>, <see cref="MeshDecimator"/>), which has no CuMesh counterpart check: the operations are the same, the meshes are not compared
/// triangle by triangle (CuMesh cannot be built here), so the result is checked by its properties (closed, manifold, inside the cube, at the target size).
/// <para>The tiled repair (<c>repair_tiles</c>, for a scene cut into chunks) is not here.</para>
/// <para>Non-commercial: Grog3D is released under the FAIR Noncommercial Research License; not for a hosted service.</para></summary>
public static class Grog3DMeshRepair
{
    /// <summary>Holes up to this perimeter are closed before the remesh and after each simplification (<c>INITIAL_HOLE_PERIMETER</c>), in cube units.</summary>
    public const double InitialHolePerimeter = 3e-2;

    /// <summary>The second hole fill before the remesh closes everything up to this perimeter (<c>GLOBAL_HOLE_PERIMETER</c>).</summary>
    public const double GlobalHolePerimeter = 1.0;

    /// <summary>Half the thickness of the remesh shell in voxels (<c>REMESH_BAND</c>) and how far vertices move back to the input (<c>REMESH_PROJECT</c>).</summary>
    public const double RemeshBand = 1.0, RemeshProject = 0.9;

    /// <summary>Largest remesh grid (<c>MAX_REMESH_RESOLUTION</c>).</summary>
    public const int MaxRemeshResolution = 2048;

    /// <summary>Components with less area than this (cube units squared) go (<c>remove_small_connected_components(1e-5)</c>).</summary>
    public const double SmallComponentArea = 1e-5;

    /// <summary>The smallest resolution that is at least <paramref name="resolution"/> and halves evenly down to a base grid of at most 32 (<c>remesh_resolution</c>).</summary>
    public static int RemeshResolution(int resolution)
    {
        if (resolution < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(resolution), "Resolution must be positive.");
        }

        int step = 1;
        while (CeilDiv(resolution, step) > 32)
        {
            step *= 2;
        }

        return CeilDiv(resolution, step) * step;
    }

    /// <summary>The most faces a target may name: the first decimation aims at three times the target, which must stay an <see cref="int"/>.</summary>
    public const int MaxTargetFaces = int.MaxValue / 3;

    /// <summary>Refuses a target outside [1, <see cref="MaxTargetFaces"/>].</summary>
    public static void RequireTargetFaces(int targetFaces)
    {
        if (targetFaces < 1 || targetFaces > MaxTargetFaces)
        {
            throw new ArgumentOutOfRangeException(nameof(targetFaces), targetFaces, $"The target face count must be within [1, {MaxTargetFaces}].");
        }
    }

    /// <summary>Repairs <paramref name="mesh"/> (vertices in the cube) at <paramref name="resolution"/> voxels across, simplified to about <paramref name="targetFaces"/> faces.
    /// As upstream's remesh does, the result keeps both sheets of the narrow band (an outer and an inner surface, each closed, pulled back onto the input); with
    /// <paramref name="outerShellOnly"/> the inner sheets are dropped, which halves the faces.</summary>
    /// <exception cref="ArgumentException">The mesh has no triangles.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="targetFaces"/> is not within [1, <see cref="MaxTargetFaces"/>].</exception>
    public static Mesh Repair(Mesh mesh, int resolution, int targetFaces, bool outerShellOnly = false, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mesh);
        if (mesh.TriangleCount == 0)
        {
            throw new ArgumentException("The mesh has no triangles.", nameof(mesh));
        }

        RequireTargetFaces(targetFaces);

        resolution = Math.Min(resolution, MaxRemeshResolution);
        Mesh m = MeshCleaner.FillHoles(mesh, InitialHolePerimeter);
        m = MeshCleaner.FillHoles(m, GlobalHolePerimeter);
        cancellationToken.ThrowIfCancellationRequested();
        m = NarrowBandRemesher.Remesh(
            m,
            new NarrowBandRemeshOptions
            {
                Resolution = RemeshResolution(resolution),
                Band = RemeshBand,
                ProjectBack = RemeshProject,
                OuterShellOnly = outerShellOnly,
                Center = Vector3.Zero,
                Scale = (resolution + 3 * RemeshBand) / resolution,
            },
            cancellationToken: cancellationToken);
        foreach (int target in new[] { checked(targetFaces * 3), targetFaces })
        {
            cancellationToken.ThrowIfCancellationRequested();
            m = MeshCleaner.FillHoles(m, InitialHolePerimeter);
            m = MeshDecimator.Decimate(m, target, cancellationToken: cancellationToken);
            m = MeshCleaner.RemoveDuplicateFaces(m);
            m = MeshCleaner.RepairNonManifoldEdges(m);
            m = MeshCleaner.RemoveSmallComponents(m, Math.Min(1.0, SmallComponentArea / Math.Max(Area(m), 1e-30)));
        }

        m = MeshCleaner.FillHoles(m, InitialHolePerimeter);
        return MeshOps.ComputeVertexNormals(MeshCleaner.UnifyOrientation(m));
    }

    private static int CeilDiv(int value, int by) => (value + by - 1) / by;

    private static double Area(Mesh mesh)
    {
        double total = 0;
        float[] v = mesh.Vertices;
        int[] t = mesh.Indices;
        for (int f = 0; f < t.Length; f += 3)
        {
            Vector3 a = new(v[t[f] * 3], v[t[f] * 3 + 1], v[t[f] * 3 + 2]);
            Vector3 b = new(v[t[f + 1] * 3], v[t[f + 1] * 3 + 1], v[t[f + 1] * 3 + 2]);
            Vector3 c = new(v[t[f + 2] * 3], v[t[f + 2] * 3 + 1], v[t[f + 2] * 3 + 2]);
            total += 0.5 * Vector3.Cross(b - a, c - a).Length();
        }

        return total;
    }
}
