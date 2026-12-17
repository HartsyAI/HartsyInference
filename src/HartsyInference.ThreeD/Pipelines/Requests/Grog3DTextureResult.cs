using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Io;
using HartsyInference.ThreeD.Models.Grog3D;

namespace HartsyInference.ThreeD.Pipelines.Requests;

/// <summary>A textured Grog3D scene: the baked mesh with UVs in the first photo's camera frame (VGGT-Omega's units), and its PBR material.</summary>
/// <param name="Mesh">The simplified, unwrapped mesh in the scene's frame.</param>
/// <param name="Material">Base colour, metallic, roughness and alpha atlases aligned to the mesh's UVs.</param>
/// <param name="CoveredTexels">Atlas texels the bake wrote directly; the rest were inpainted.</param>
/// <param name="Warnings">What the caller should know about the result; empty when nothing is wrong.</param>
public sealed record Grog3DTextureResult(Mesh Mesh, PbrMaterial Material, int CoveredTexels, IReadOnlyList<string> Warnings)
{
    /// <summary>The upright GLB: the mesh stays in camera 0's frame and one root node turns it to glTF's y up, as <see cref="Grog3DGlb"/> does for the untextured mesh.</summary>
    public byte[] ToGlb() => GlbFrame.Wrap(PbrGlbWriter.Write(Mesh, Material, new PbrGlbOptions { DoubleSided = true }), Grog3DGlb.YUpFromCamera);
}
