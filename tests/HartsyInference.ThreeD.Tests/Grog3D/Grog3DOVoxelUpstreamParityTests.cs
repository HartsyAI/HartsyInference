using HartsyInference.ThreeD.Geometry.Ops;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>
/// The O-Voxel grid of a mesh against the release's own <c>mesh_to_ovoxel</c> (<c>tools/parity/grog3d_texture_reference.py ovoxel</c>: the release's Python in torch on the CPU, its
/// crossing kernel compiled from the release's CUDA source as plain C++). Env: <c>GROG3D_UP_MESH</c> (the raw mesh both sides read) and <c>GROG3D_UP_OVOXEL</c> (upstream's grid).
/// </summary>
[Trait("Category", "Integration")]
public sealed class Grog3DOVoxelUpstreamParityTests
{
    private readonly ITestOutputHelper _output;

    public Grog3DOVoxelUpstreamParityTests(ITestOutputHelper output) => _output = output;

    [RealWeightsFact("GROG3D_UP_MESH", "GROG3D_UP_OVOXEL")]
    public void TheOVoxelGridOfAMesh_MatchesUpstream()
    {
        using BinaryReader mesh = new(File.OpenRead(Environment.GetEnvironmentVariable("GROG3D_UP_MESH")!));
        int vertexCount = mesh.ReadInt32();
        int faceCount = mesh.ReadInt32();
        float[] vertices = new float[vertexCount * 3];
        for (int i = 0; i < vertices.Length; i++)
        {
            vertices[i] = mesh.ReadSingle();
        }

        int[] faces = new int[faceCount * 3];
        for (int i = 0; i < faces.Length; i++)
        {
            faces[i] = mesh.ReadInt32();
        }

        using BinaryReader reference = new(File.OpenRead(Environment.GetEnvironmentVariable("GROG3D_UP_OVOXEL")!));
        int count = reference.ReadInt32();
        int[] upCoords = new int[count * 3];
        for (int i = 0; i < upCoords.Length; i++)
        {
            upCoords[i] = reference.ReadInt32();
        }

        byte[] upLocal = reference.ReadBytes(count * 3);
        byte[] upFlags = reference.ReadBytes(count);
        float[] upOrigin = [reference.ReadSingle(), reference.ReadSingle(), reference.ReadSingle()];
        float upSide = reference.ReadSingle();

        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        OVoxelGrid grid = OVoxelBuilder.Build(vertices, faces, 512);
        _output.WriteLine($"engine build {clock.Elapsed.TotalSeconds:F1} s; {grid.Count} cells vs upstream {count}");

        // The cube is arithmetic on the mesh's bound: bit-equal.
        Assert.Equal(upSide, grid.Side);
        Assert.Equal(upOrigin, new float[] { grid.Origin.X, grid.Origin.Y, grid.Origin.Z });

        // Cell sets: the same cell appears on both sides; count what is not shared.
        Dictionary<long, int> upRow = new(count);
        for (int i = 0; i < count; i++)
        {
            upRow[Key(upCoords, i)] = i;
        }

        int shared = 0, flagMismatch = 0, localOff = 0, localOffBy1 = 0;
        for (int i = 0; i < grid.Count; i++)
        {
            if (!upRow.TryGetValue(Key(grid.Coords, i), out int j))
            {
                continue;
            }

            shared++;
            int upBits = upFlags[j];
            int bits = (grid.Intersected[i * 3] ? 1 : 0) | (grid.Intersected[i * 3 + 1] ? 2 : 0) | (grid.Intersected[i * 3 + 2] ? 4 : 0);
            if (bits != upBits)
            {
                flagMismatch++;
            }

            for (int a = 0; a < 3; a++)
            {
                int d = Math.Abs(grid.Local[i * 3 + a] - upLocal[j * 3 + a]);
                if (d > 0)
                {
                    localOff++;
                }

                if (d > 1)
                {
                    localOffBy1++;
                }
            }
        }

        _output.WriteLine($"shared cells {shared} of engine {grid.Count} / upstream {count}; flag mismatches {flagMismatch}; offsets differing {localOff} of {shared * 3}, by more than one byte {localOffBy1}");
        Assert.True(Math.Abs(grid.Count - count) <= count * 1e-4 + 2, $"cell counts {grid.Count} vs {count}");
        Assert.True(shared >= count * (1 - 1e-4), $"only {shared} of {count} upstream cells are in the engine's grid");
        Assert.True(flagMismatch <= shared * 1e-4, $"{flagMismatch} flag mismatches");
        Assert.True(localOffBy1 <= shared * 3 * 1e-4, $"{localOffBy1} offsets differ by more than one byte");
    }

    private static long Key(int[] coords, int i) => ((long)coords[i * 3] * 512 + coords[i * 3 + 1]) * 512 + coords[i * 3 + 2];
}
