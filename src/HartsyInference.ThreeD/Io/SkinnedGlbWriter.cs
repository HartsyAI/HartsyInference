using System.Buffers.Binary;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Document;
using HartsyInference.ThreeD.Geometry;

namespace HartsyInference.ThreeD.Io;

/// <summary>
/// Writes a skinned triangle mesh to binary glTF 2.0: one mesh node bound to a skin, one node per bone (rest pose is translation
/// only), inverse bind matrices, and up to four influences per vertex as <c>JOINTS_0</c> / <c>WEIGHTS_0</c>. Positions, normals,
/// UVs and vertex colors of the mesh are kept when present. Separate from the hair-card writer, whose records it does not touch.
/// </summary>
public static class SkinnedGlbWriter
{
    internal const int Influences = 4;

    internal sealed record Binding(IReadOnlyList<SkinnedBone> Bones, int[] Joints, float[] Weights);

    /// <param name="mesh">The mesh to export, in the same space as the bone positions.</param>
    /// <param name="bones">Rest-pose bones; at least one.</param>
    /// <param name="joints">Bone index per influence slot, length <c>4 * VertexCount</c>.</param>
    /// <param name="weights">Weight per slot, length <c>4 * VertexCount</c>; each vertex's slots sum to 1.</param>
    public static byte[] Write(Mesh mesh, IReadOnlyList<SkinnedBone> bones, int[] joints, float[] weights)
    {
        ArgumentNullException.ThrowIfNull(mesh);
        return WriteDocument(new MeshDocument { Primitives = [new MeshPrimitive { Geometry = mesh }] }, bones, joints, weights);
    }

    /// <summary>Writes one skin across the document's primitives. Influences follow the vertex order of
    /// <see cref="MeshDocument.Merge"/>. Each primitive keeps its own indices, UVs and material.</summary>
    public static byte[] WriteDocument(MeshDocument document, IReadOnlyList<SkinnedBone> bones, int[] joints, float[] weights)
    {
        ArgumentNullException.ThrowIfNull(document);
        ArgumentNullException.ThrowIfNull(bones);
        ArgumentNullException.ThrowIfNull(joints);
        ArgumentNullException.ThrowIfNull(weights);
        if (document.Primitives.Count == 0 || document.Primitives.Any(p => p.Geometry.VertexCount == 0 || p.Geometry.TriangleCount == 0))
        {
            throw new HartsyInferenceException("Skinned GLB needs a mesh with geometry.");
        }

        if (bones.Count == 0)
        {
            throw new HartsyInferenceException("Skinned GLB needs at least one bone.");
        }

        if (joints.Length != Influences * document.VertexCount || weights.Length != joints.Length)
        {
            throw new HartsyInferenceException(
                $"Skinned GLB needs {Influences} influences per vertex; "
                + $"got {joints.Length} joints, {weights.Length} weights, {document.VertexCount} vertices.");
        }

        for (int i = 0; i < bones.Count; i++)
        {
            if (bones[i].Parent >= i || bones[i].Parent < -1)
            {
                throw new HartsyInferenceException($"Bone {i} has parent {bones[i].Parent}; parents must precede their children.");
            }
        }

        foreach (int joint in joints)
        {
            if (joint < 0 || joint >= bones.Count || joint > ushort.MaxValue)
            {
                throw new HartsyInferenceException($"Skin joint index {joint} is outside the {bones.Count} bones.");
            }
        }

        return MeshDocumentGlbWriter.Write(document, new Binding(bones, joints, weights));
    }

    internal static void WriteNodes(Utf8JsonWriter w, IReadOnlyList<SkinnedBone> bones, int bind)
    {
        w.WriteNumber("scene", 0);
        w.WriteStartArray("scenes");
        w.WriteStartObject();
        w.WriteStartArray("nodes");
        w.WriteNumberValue(0);
        for (int i = 0; i < bones.Count; i++)
        {
            if (bones[i].Parent < 0)
            {
                w.WriteNumberValue(1 + i);
            }
        }

        w.WriteEndArray();
        w.WriteEndObject();
        w.WriteEndArray();

        w.WriteStartArray("nodes");
        w.WriteStartObject();
        w.WriteString("name", "mesh");
        w.WriteNumber("mesh", 0);
        w.WriteNumber("skin", 0);
        w.WriteEndObject();
        for (int i = 0; i < bones.Count; i++)
        {
            WriteBoneNode(w, bones, i);
        }

        w.WriteEndArray();

        w.WriteStartArray("skins");
        w.WriteStartObject();
        w.WriteNumber("inverseBindMatrices", bind);
        // A skeleton node must be a common ancestor. Independent roots have no such bone.
        if (bones.Count(bone => bone.Parent < 0) == 1)
            w.WriteNumber("skeleton", 1);
        w.WriteStartArray("joints");
        for (int i = 0; i < bones.Count; i++)
        {
            w.WriteNumberValue(1 + i);
        }

        w.WriteEndArray();
        w.WriteEndObject();
        w.WriteEndArray();
    }

    private static void WriteBoneNode(Utf8JsonWriter w, IReadOnlyList<SkinnedBone> bones, int i)
    {
        SkinnedBone bone = bones[i];
        (float X, float Y, float Z) parentHead = bone.Parent < 0 ? (0f, 0f, 0f) : bones[bone.Parent].Head;
        w.WriteStartObject();
        w.WriteString("name", bone.Name);
        WriteFloatArray(w, "translation", [bone.Head.X - parentHead.X, bone.Head.Y - parentHead.Y, bone.Head.Z - parentHead.Z]);
        List<int> children = [];
        for (int c = i + 1; c < bones.Count; c++)
        {
            if (bones[c].Parent == i)
            {
                children.Add(1 + c);
            }
        }

        if (children.Count > 0)
        {
            w.WriteStartArray("children");
            foreach (int child in children)
            {
                w.WriteNumberValue(child);
            }

            w.WriteEndArray();
        }

        w.WriteStartObject("extras");
        WriteFloatArray(w, "tail", [bone.Tail.X, bone.Tail.Y, bone.Tail.Z]);
        w.WriteEndObject();
        w.WriteEndObject();
    }

    private static void WriteFloatArray(Utf8JsonWriter w, string name, float[] values)
    {
        w.WriteStartArray(name);
        foreach (float value in values)
        {
            w.WriteNumberValue(value);
        }

        w.WriteEndArray();
    }

    internal static float[] InverseBind(IReadOnlyList<SkinnedBone> bones)
    {
        float[] matrices = new float[16 * bones.Count];
        for (int i = 0; i < bones.Count; i++)
        {
            int at = 16 * i;
            matrices[at] = matrices[at + 5] = matrices[at + 10] = matrices[at + 15] = 1f;
            matrices[at + 12] = -bones[i].Head.X;
            matrices[at + 13] = -bones[i].Head.Y;
            matrices[at + 14] = -bones[i].Head.Z;
        }

        return matrices;
    }

    /// <summary>glTF expects joint index zero in unused slots. Keep every nonzero influence, however small.</summary>
    internal static byte[] JointBytes(ReadOnlySpan<int> values, ReadOnlySpan<float> weights)
    {
        byte[] bytes = new byte[2 * values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            if (weights[i] != 0f)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2 * i), (ushort)values[i]);
            }
        }

        return bytes;
    }
}
