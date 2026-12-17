using System.Numerics;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Io;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The GLB of a Grog3D mesh. The mesh itself stays in camera 0's frame (OpenCV axes: x right, y down, z forward, as upstream writes its files); glTF is y up, so the GLB
/// carries one root node that turns the scene 180 degrees about x. The vertex data is untouched and the scale is kept: the units are VGGT-Omega's, not metres.</summary>
public static class Grog3DGlb
{
    /// <summary>Camera 0's frame to glTF's: (x, y, z) becomes (x, -y, -z), a proper rotation, so triangle winding and normals stay valid.</summary>
    public static Matrix4x4 YUpFromCamera { get; } = new(1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1);

    /// <summary>The upright GLB of <paramref name="mesh"/>, in the scene's own units.</summary>
    public static byte[] Write(Mesh mesh) => GlbFrame.Wrap(GlbWriter.Write(mesh), YUpFromCamera);
}
