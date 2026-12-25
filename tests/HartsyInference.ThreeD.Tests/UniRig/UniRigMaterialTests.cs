using System.Buffers.Binary;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Document;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Io;
using HartsyInference.ThreeD.Models.UniRig;
using HartsyInference.ThreeD.Pipelines;

namespace HartsyInference.ThreeD.Tests.UniRig;

public sealed class UniRigMaterialTests
{
    internal static MeshImage Pixel() => new("image/png", Convert.FromBase64String(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="));

    [Fact]
    public void WeldedSeamKeepsItsTwoUvsMaterialsAndJointRows()
    {
        Mesh a = new()
        {
            Vertices = [0, 0, 0, 1, 0, 0, 0, 1, 0], Indices = [0, 1, 2],
            Uvs = [0, 0, 1, 0, 0, 1], Normals = [0, 0, 1, 0, 0, 1, 0, 0, 1]
        };
        Mesh b = new()
        {
            Vertices = [1, 0, 0, 1, 1, 0, 0, 1, 0], Indices = [0, 1, 2],
            Uvs = [0, 1, 1, 1, 0, 0], VertexColors = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        };
        MeshImage pixel = Pixel();
        MeshDocument source = new()
        {
            Primitives = [new() { Geometry = a, Material = 1 }, new() { Geometry = b, Material = 0 }],
            Materials = [new() { Name = "left", BaseColor = pixel }, new() { Name = "right", MetallicRoughness = pixel, DoubleSided = true }],
        };
        MeshDocument input = MeshDocumentReader.Read(MeshDocumentGlbWriter.Write(source), "glb");
        UniRigPreparedMesh prepared = UniRigMeshPrep.Prepare(input.MergeGeometry());
        Assert.Equal(4, prepared.VertexCount);
        Assert.Equal(prepared.SourceVertex[1], prepared.SourceVertex[3]);
        UniRigSkeleton bones = new()
        {
            Names = ["root", "child"], Parents = [-1, 0], Parts = [],
            Joints = [0, 0, 0, 0, 1, 0], Tails = [0, 1, 0, 0, 2, 0]
        };
        float[] weights = new float[8];
        for (int i = 0; i < 4; i++)
        {
            weights[2 * i] = i * 0.25f;
            weights[2 * i + 1] = 1 - weights[2 * i];
        }
        UniRigSkinResult skin = new() { JointCount = 2, VertexCount = 4, Weights = weights };
        byte[] glb = UniRigPipeline.WriteGlb(input, prepared, bones, skin);
        MeshDocument output = GlbReader.ParseDocument(glb);
        Assert.True(output.HasSkin);
        Assert.Equal(2, output.Primitives.Count);
        Assert.Equal(1, output.Primitives[0].Material);
        Assert.Equal(0, output.Primitives[1].Material);
        Assert.Equal(a.Uvs, output.Primitives[0].Geometry.Uvs);
        Assert.Equal(b.Uvs, output.Primitives[1].Geometry.Uvs);
        Assert.Equal(b.VertexColors, output.Primitives[1].Geometry.VertexColors);
        Assert.Equal(a.Normals, output.Primitives[0].Geometry.Normals);
        Assert.Equal(pixel.Data, output.Materials[0].BaseColor!.Data);
        Assert.Equal(pixel.Data, output.Materials[1].MetallicRoughness!.Data);
        Assert.True(output.Materials[1].DoubleSided);

        int length = BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12));
        using JsonDocument doc = JsonDocument.Parse(glb.AsMemory(20, length));
        JsonElement root = doc.RootElement;
        Assert.Equal(1, root.GetProperty("images").GetArrayLength());
        int Offset(JsonElement attrs, string key)
        {
            JsonElement accessor = root.GetProperty("accessors")[attrs.GetProperty(key).GetInt32()];
            Assert.Equal(3, accessor.GetProperty("count").GetInt32());
            JsonElement view = root.GetProperty("bufferViews")[accessor.GetProperty("bufferView").GetInt32()];
            return 28 + length + view.GetProperty("byteOffset").GetInt32();
        }

        int vertex = 0;
        foreach (JsonElement primitive in root.GetProperty("meshes")[0].GetProperty("primitives").EnumerateArray())
        {
            JsonElement attrs = primitive.GetProperty("attributes");
            int j = Offset(attrs, "JOINTS_0"), w = Offset(attrs, "WEIGHTS_0");
            for (int i = 0; i < 3; i++, vertex++)
            {
                float[] row = new float[2];
                for (int k = 0; k < 4; k++)
                {
                    int joint = BinaryPrimitives.ReadUInt16LittleEndian(glb.AsSpan(j + (4 * i + k) * 2));
                    row[joint] += BinaryPrimitives.ReadSingleLittleEndian(glb.AsSpan(w + (4 * i + k) * 4));
                }
                Assert.Equal(weights[2 * prepared.SourceVertex[vertex]], row[0]);
                Assert.Equal(1f, row.Sum());
            }
        }
        Assert.Equal(6, vertex);
    }

    [Fact]
    public void EmptyDocumentIsRejectedBeforeLoading()
        => Assert.Throws<HartsyInferenceException>(() => UniRigPipeline.ValidateDocument(new MeshDocument { Primitives = [] }));
}
