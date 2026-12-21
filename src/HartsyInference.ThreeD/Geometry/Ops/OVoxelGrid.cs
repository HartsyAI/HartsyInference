using System.Numerics;

namespace HartsyInference.ThreeD.Geometry.Ops;

/// <summary>
/// A mesh as the shape VAE encoder reads it: the occupied cells of a <c>Resolution^3</c> lattice, the dual vertex of each as a byte offset inside its cell, and the three
/// edge flags. The lattice covers the cube <c>[Origin, Origin + Side)^3</c> of the mesh's own frame.
/// </summary>
/// <param name="Coords">Cell coordinates <c>[N·3]</c> in lattice order.</param>
/// <param name="Local">The dual vertex inside its cell, <c>[N·3]</c> bytes: 0 is the cell's low corner, 255 its high corner.</param>
/// <param name="Intersected">The edge flags <c>[N·3]</c>.</param>
/// <param name="Resolution">Cells per axis.</param>
/// <param name="Origin">The low corner of the cube in the mesh's frame.</param>
/// <param name="Side">The cube's edge length in the mesh's frame.</param>
public sealed record OVoxelGrid(int[] Coords, byte[] Local, bool[] Intersected, int Resolution, Vector3 Origin, float Side)
{
    /// <summary>The number of occupied cells.</summary>
    public int Count => Coords.Length / 3;

    /// <summary>The dual-vertex offsets as the encoder reads them: <see cref="Local"/> over 255, <c>[N·3]</c>.</summary>
    public float[] Offsets()
    {
        float[] offsets = new float[Local.Length];
        for (int i = 0; i < offsets.Length; i++)
        {
            offsets[i] = Local[i] / 255f;
        }

        return offsets;
    }
}
