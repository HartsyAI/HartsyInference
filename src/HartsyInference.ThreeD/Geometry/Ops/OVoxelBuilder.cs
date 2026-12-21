using System.Numerics;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// A triangle mesh to the packed O-Voxel grid the shape VAE encoder reads (the release's <c>mesh_to_ovoxel</c>, single-cube mode): fit the mesh's bound padded on
/// every side into a cube, weld it, bisect triangles longer than three voxels, find the grid-edge crossings, keep one row per cell with the mean crossing as its dual
/// vertex, keep the edge flags whose four cells exist, and quantise the offsets to bytes (truncating) as the training corpus stored them.
/// </summary>
public static class OVoxelBuilder
{
    /// <summary>The release's cube padding per side, as a fraction of the mesh's longest extent.</summary>
    public const double DefaultPadding = 0.02;

    /// <summary>The release's weld tolerance, in cube units.</summary>
    public const float WeldTolerance = 1e-5f;

    /// <summary>Builds the grid of a mesh at <paramref name="resolution"/> cells per axis.</summary>
    /// <param name="vertices">Vertex positions <c>[V·3]</c>.</param>
    /// <param name="faces">Triangle vertex indices <c>[F·3]</c>.</param>
    /// <param name="resolution">Cells per axis (512 for the release).</param>
    /// <param name="padding">Cube padding per side as a fraction of the longest extent.</param>
    /// <param name="cancellationToken">Observed between stages and inside the crossing search.</param>
    /// <exception cref="ArgumentException">The mesh has no triangles or an index outside the vertex array.</exception>
    /// <exception cref="HartsyInferenceException">Welding removes every triangle, or subdivision fails.</exception>
    public static OVoxelGrid Build(
        float[] vertices, int[] faces, int resolution = 512, double padding = DefaultPadding, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(vertices);
        ArgumentNullException.ThrowIfNull(faces);
        ArgumentOutOfRangeException.ThrowIfLessThan(resolution, 1);
        if (vertices.Length == 0 || vertices.Length % 3 != 0 || faces.Length == 0 || faces.Length % 3 != 0)
        {
            throw new ArgumentException("The mesh needs vertices and triangles as flat arrays of triples.");
        }

        int vertexCount = vertices.Length / 3;
        foreach (int index in faces)
        {
            if ((uint)index >= (uint)vertexCount)
            {
                throw new ArgumentException($"A triangle index {index} lies outside the {vertexCount} vertices.", nameof(faces));
            }
        }

        // The prep cube: the bound padded on every side, centred, cubic.
        Vector3 lo = new(float.PositiveInfinity), hi = new(float.NegativeInfinity);
        for (int i = 0; i < vertexCount; i++)
        {
            Vector3 p = new(vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]);
            lo = Vector3.Min(lo, p);
            hi = Vector3.Max(hi, p);
        }

        Vector3 extent = hi - lo;
        float side = MathF.Max(extent.X, MathF.Max(extent.Y, extent.Z)) * (float)(1.0 + 2.0 * padding);
        Vector3 origin = (lo + hi) * 0.5f - new Vector3(side * 0.5f);
        float[] normalized = new float[vertices.Length];
        for (int i = 0; i < vertices.Length; i += 3)
        {
            normalized[i] = (vertices[i] - origin.X) / side - 0.5f;
            normalized[i + 1] = (vertices[i + 1] - origin.Y) / side - 0.5f;
            normalized[i + 2] = (vertices[i + 2] - origin.Z) / side - 0.5f;
        }

        cancellationToken.ThrowIfCancellationRequested();
        (float[] welded, int[] weldedFaces) = QuantizedVertexWeld.Weld(normalized, faces, WeldTolerance);
        cancellationToken.ThrowIfCancellationRequested();
        (float[] split, int[] splitFaces) = LongFaceBisector.Bisect(welded, weldedFaces, resolution);
        cancellationToken.ThrowIfCancellationRequested();
        GridCrossingRecords records = GridCrossings.Find(split, splitFaces, resolution, cancellationToken);
        if (records.TruncatedTriangles != 0)
        {
            throw new HartsyInferenceException($"{records.TruncatedTriangles} triangles lost surface to the crossing span bound after subdivision.");
        }

        CrossingCells cells = GridCrossingReducer.Reduce(records);
        bool[] flags = QuadFeasibility.Filter(cells);
        int n = cells.Count;
        byte[] local = new byte[n * 3];
        for (int i = 0; i < n * 3; i++)
        {
            float offset = cells.MeanPoints[i] * resolution - cells.Coords[i];
            local[i] = (byte)(Math.Clamp(offset, 0f, 1f) * 255f);
        }

        return new OVoxelGrid(cells.Coords, local, flags, resolution, origin, side);
    }
}
