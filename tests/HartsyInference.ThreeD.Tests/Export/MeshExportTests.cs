using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using HartsyInference.ThreeD.Document;
using HartsyInference.ThreeD.Export;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Io;

namespace HartsyInference.ThreeD.Tests.Export;

/// <summary>The document model and its exporters: what each format carries, what it reports dropping, and that a glb survives a write and a read.</summary>
public sealed class MeshExportTests
{
    private static MeshImage Png(byte seed) =>
        new("image/png", PngTextureEncoder.Encode(new TextureImage(2, 2, 3, [.. Enumerable.Range(0, 12).Select(i => (byte)(seed + i))])));

    private static MeshDocument Sample(bool hadMotion = false)
    {
        MeshImage baseColor = Png(10), normal = Png(40), metalRough = Png(80);
        Mesh quad = new()
        {
            Vertices = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
            Indices = [0, 1, 2, 0, 2, 3],
            Normals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
            Uvs = [0, 0, 1, 0, 1, 1, 0, 1],
            VertexColors = [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
        };
        Mesh triangle = new()
        {
            Vertices = [2, 0, 0, 3, 0, 0, 2, 1, 0],
            Indices = [0, 1, 2],
            Normals = [0, 0, 1, 0, 0, 1, 0, 0, 1],
            Uvs = [0, 0, 1, 0, 0, 1],
            VertexColors = [0, 0, 0, 1, 1, 1, 0.5f, 0.5f, 0.5f],
        };
        return new MeshDocument
        {
            Primitives = [new MeshPrimitive { Geometry = quad, Material = 0 }, new MeshPrimitive { Geometry = triangle, Material = 1 }],
            Materials =
            [
                new MeshMaterial { Name = "skin", BaseColor = baseColor, Normal = normal, MetallicRoughness = metalRough, Metallic = 0.2f, Roughness = 0.7f },
                new MeshMaterial { BaseColorFactor = [1f, 0f, 0f, 0.5f], AlphaMode = MeshAlphaMode.Blend, DoubleSided = true },
            ],
            Animations = hadMotion ? ["walk"] : [],
            HasSkin = hadMotion,
            AssetExtrasJson = """{"hartsyinference":{"seed":7}}""",
        };
    }

    [Fact]
    public void AGlbKeepsGeometryAttributesMaterialsImagesAndItsExtrasThroughAWriteAndARead()
    {
        MeshDocument source = Sample();

        MeshDocument read = GlbReader.ParseDocument(MeshDocumentGlbWriter.Write(source));

        Assert.Equal(2, read.Primitives.Count);
        Assert.Equal(source.Primitives[0].Geometry.Vertices, read.Primitives[0].Geometry.Vertices);
        Assert.Equal(source.Primitives[0].Geometry.Indices, read.Primitives[0].Geometry.Indices);
        Assert.Equal(source.Primitives[0].Geometry.Uvs, read.Primitives[0].Geometry.Uvs);
        Assert.Equal(source.Primitives[1].Geometry.VertexColors, read.Primitives[1].Geometry.VertexColors);
        Assert.Equal(2, read.Materials.Count);
        Assert.Equal(source.Materials[0].BaseColor!.Data, read.Materials[0].BaseColor!.Data);
        Assert.Equal(source.Materials[0].Normal!.Data, read.Materials[0].Normal!.Data);
        Assert.Equal(source.Materials[0].MetallicRoughness!.Data, read.Materials[0].MetallicRoughness!.Data);
        Assert.Equal((0.2f, 0.7f, "skin"), (read.Materials[0].Metallic, read.Materials[0].Roughness, read.Materials[0].Name));
        Assert.Equal(MeshAlphaMode.Blend, read.Materials[1].AlphaMode);
        Assert.True(read.Materials[1].DoubleSided);
        Assert.Equal(1, read.Primitives[1].Material);
        Assert.Contains("\"seed\":7", read.AssetExtrasJson);
    }

    [Fact]
    public void ADocumentMergeKeepsAnAttributeOnlyWhenEveryPrimitiveHasIt()
    {
        MeshDocument source = Sample();
        source.Primitives[1].Geometry.Uvs = null;

        Mesh merged = source.Merge();

        Assert.Null(merged.Uvs);
        Assert.NotNull(merged.Normals);
        Assert.Equal(7, merged.VertexCount);
        Assert.Equal([0, 1, 2, 0, 2, 3, 4, 5, 6], merged.Indices);
    }

    private static byte[] RawGlb(string extraRoot, string primitives)
    {
        string json = $$"""
            {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
             "meshes":[{"primitives":[{{primitives}}]}],
             "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
             "bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]{{extraRoot}}}
            """;
        byte[] bin = new byte[36];
        BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(12), 1f);
        BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(28), 1f);
        return GlbContainer.Assemble(Encoding.UTF8.GetBytes(json), bin);
    }

    [Fact]
    public void SharedImageKeepsSeparateSamplersWithoutDuplicatingItsBytes()
    {
        string data = Convert.ToBase64String(Png(10).Data);
        byte[] glb = RawGlb($$$"""
            ,"images":[{"uri":"data:image/png;base64,{{{data}}}"}],
            "samplers":[{"wrapS":33648,"minFilter":9728}],
            "textures":[{"source":0,"sampler":0},{"source":0}],
            "materials":[{"normalTexture":{"index":0},"emissiveTexture":{"index":1}}]
            """, """{"attributes":{"POSITION":0},"material":0}""");
        MeshDocument input = GlbReader.ParseDocument(glb);
        Assert.Empty(input.Notes);
        using JsonDocument json = JsonDocument.Parse(GlbContainer.Split(MeshDocumentGlbWriter.Write(input)).Json);
        JsonElement root = json.RootElement;
        Assert.Single(root.GetProperty("images").EnumerateArray());
        JsonElement sampler = Assert.Single(root.GetProperty("samplers").EnumerateArray());
        Assert.Equal(33648, sampler.GetProperty("wrapS").GetInt32());
        Assert.Equal(9728, sampler.GetProperty("minFilter").GetInt32());
        Assert.False(sampler.TryGetProperty("magFilter", out _));
        Assert.False(sampler.TryGetProperty("wrapT", out _));
        Assert.Equal(0, root.GetProperty("textures")[0].GetProperty("sampler").GetInt32());
        Assert.False(root.GetProperty("textures")[1].TryGetProperty("sampler", out _));
        MeshExport obj = new ObjExporter().Export(input, "shared");
        Assert.Contains(obj.Notes, note => note.Contains("wrap and filter"));
        Assert.Single(obj.Files, f => f.ContentType == "image/png");
    }

    [Theory]
    [InlineData("9", "{}")]
    [InlineData("0", "{\"magFilter\":9987}")]
    [InlineData("0", "{\"wrapT\":\"repeat\"}")]
    public void BadSamplerKeepsItsImageWithANote(string index, string sampler)
    {
        string data = Convert.ToBase64String(Png(10).Data);
        byte[] glb = RawGlb($$$"""
            ,"images":[{"uri":"data:image/png;base64,{{{data}}}"}],"samplers":[{{{sampler}}}],
            "textures":[{"source":0,"sampler":{{{index}}}}],"materials":[{"normalTexture":{"index":0}}]
            """, """{"attributes":{"POSITION":0},"material":0}""");
        MeshDocument input = GlbReader.ParseDocument(glb);
        Assert.Equal(Png(10).Data, input.Materials[0].Normal!.Data);
        Assert.Contains("default sampling", Assert.Single(input.Notes));
    }

    [Fact]
    public void APrimitiveWithoutIndicesIsReadAsATriangleSoup()
    {
        byte[] glb = RawGlb("", """{"attributes":{"POSITION":0}}""");

        MeshDocument document = GlbReader.ParseDocument(glb);

        Assert.Equal([0, 1, 2], document.Primitives.Single().Geometry.Indices);
        Assert.Equal([0, 1, 2], GlbReader.Parse(glb).Indices);
    }

    // A file shaped like a painted result with broken extras: a NaN normal, a texture that names an image that is not there, and a material with a bad factor.
    private static byte[] BrokenExtrasGlb()
    {
        const string json = """
            {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
             "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"material":0}]}],
             "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},{"emissiveFactor":[1,2]}],
             "textures":[{"source":9}],"samplers":[{"magFilter":9729}],"extensionsUsed":["KHR_materials_sheen","KHR_texture_transform"],
             "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}],
             "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36}],"buffers":[{"byteLength":72}]}
            """;
        byte[] bin = new byte[72];
        BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(12), 1f);
        BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(28), 1f);
        BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(36), float.NaN);
        return GlbContainer.Assemble(Encoding.UTF8.GetBytes(json), bin);
    }

    [Fact]
    public void ParseStaysGeometryOnlyAndAcceptsAFileWhoseExtrasAreBroken()
    {
        byte[] glb = BrokenExtrasGlb();

        Mesh mesh = GlbReader.Parse(glb);

        Assert.Equal(3, mesh.VertexCount);
        Assert.Null(mesh.Normals);
        Assert.Null(mesh.Uvs);
    }

    [Fact]
    public void ParseDocumentDropsWhatItCannotReadWithANoteInsteadOfFailingTheFile()
    {
        MeshDocument document = GlbReader.ParseDocument(BrokenExtrasGlb());

        Assert.Equal(1, document.TriangleCount);
        Assert.Null(document.Primitives[0].Geometry.Normals);
        Assert.Equal(2, document.Materials.Count);
        Assert.Contains(document.Notes, n => n.StartsWith("Normals (NORMAL) could not be read"));
        Assert.Contains(document.Notes, n => n.StartsWith("Material 0: the baseColorTexture could not be read"));
        Assert.Contains(document.Notes, n => n.StartsWith("Material 1 could not be read and was replaced"));
        Assert.DoesNotContain(document.Notes, n => n.Contains("sampler"));
        Assert.Contains(document.Notes, n => n.Contains("KHR_materials_sheen, KHR_texture_transform"));
    }

    [Fact]
    public void ZeroNormalsOnVerticesNoTriangleUsesAreRepairedNotAllNormalsDropped()
    {
        // The shape of the engine's own textured outputs: smooth normals, plus a zero one on an unused vertex and on a degenerate face's corner.
        const string json = """
            {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
             "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],
             "accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5125,"count":3,"type":"SCALAR"}],
             "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":48},{"buffer":0,"byteOffset":96,"byteLength":12}],"buffers":[{"byteLength":108}]}
            """;
        byte[] bin = new byte[108];
        float[] positions = [0, 0, 0, 1, 0, 0, 0, 1, 0, 5, 5, 5];
        float[] normals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0];
        for (int i = 0; i < 12; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(i * 4), positions[i]);
            BinaryPrimitives.WriteSingleLittleEndian(bin.AsSpan(48 + i * 4), normals[i]);
        }
        BinaryPrimitives.WriteUInt32LittleEndian(bin.AsSpan(100), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(bin.AsSpan(104), 2);

        MeshDocument document = GlbReader.ParseDocument(GlbContainer.Assemble(Encoding.UTF8.GetBytes(json), bin));

        float[] read = document.Primitives.Single().Geometry.Normals!;
        Assert.Equal([0f, 0f, 1f, 0f, 0f, 1f, 0f, 0f, 1f, 0f, 1f, 0f], read);
        Assert.Contains(document.Notes, n => n.StartsWith("1 zero-length normal(s)"));
        Assert.DoesNotContain(document.Notes, n => n.StartsWith("Normals (NORMAL) could not be read"));
    }

    [Fact]
    public void AnEmptyPrimitiveIsLeftOutSoTheFileWrittenBackIsValid()
    {
        const string json = """
            {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
             "meshes":[{"primitives":[{"attributes":{"POSITION":1}},{"attributes":{"POSITION":0}}]}],
             "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"componentType":5126,"count":0,"type":"VEC3","bufferView":0}],
             "bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]}
            """;
        byte[] glb = GlbContainer.Assemble(Encoding.UTF8.GetBytes(json), new byte[36]);

        MeshDocument document = GlbReader.ParseDocument(glb);

        Assert.Single(document.Primitives);
        Assert.NotEmpty(MeshDocumentGlbWriter.Write(document));
    }

    [Fact]
    public void AnAnimatedSkinnedFileIsReadAsItsRestPoseAndSaysWhatWasLeftOut()
    {
        byte[] glb = RawGlb(""","skins":[{"joints":[0]}],"animations":[{"name":"walk"},{}]""", """{"attributes":{"POSITION":0}},{"attributes":{"POSITION":0},"mode":5}""");

        MeshDocument document = GlbReader.ParseDocument(glb);
        MeshExport export = new StlExporter().Export(document, "m");

        Assert.True(document.HasSkin);
        Assert.Equal(["walk", "animation_1"], document.Animations);
        Assert.Contains(document.Notes, n => n.Contains("strip, fan, line or point mode"));
        Assert.Contains(export.Notes, n => n.StartsWith("Static geometry only") && n.Contains("skin") && n.Contains("2 animation"));
    }

    [Fact]
    public void ObjExportWritesTheObjItsMtlAndTheImagesAndReadsBack()
    {
        MeshDocument source = Sample();

        MeshExport export = new ObjExporter().Export(source, "My Model!");

        Assert.Equal(["My_Model_.obj", "My_Model_.mtl"], export.Files.Take(2).Select(f => f.Name));
        string obj = Encoding.UTF8.GetString(export.Files[0].Data);
        string mtl = Encoding.UTF8.GetString(export.Files[1].Data);
        Assert.Contains("mtllib My_Model_.mtl", obj);
        Assert.Contains("usemtl material_1", obj);
        Assert.Contains("vt 0 1", obj);
        Assert.Contains("f 1/1/1 2/2/2 3/3/3", obj);
        Assert.Contains("f 5/5/5 6/6/6 7/7/7", obj);
        Assert.Contains("map_Kd My_Model__0_basecolor.png", mtl);
        Assert.Contains("norm My_Model__0_normal.png", mtl);
        Assert.Contains("d 0.5", mtl);
        Assert.Equal(source.Materials[0].BaseColor!.Data, export.Files.Single(f => f.Name == "My_Model__0_basecolor.png").Data);
        Assert.Contains(export.Notes, n => n.Contains("Metallic-roughness"));
        Assert.Contains(export.Notes, n => n.Contains("Vertex colours were dropped"));

        MeshDocument again = ObjDocumentReader.Parse(obj);
        Assert.Equal(source.Merge().Vertices, again.Merge().Vertices);
        Assert.Equal(source.Merge().Uvs, again.Merge().Uvs);
    }

    [Fact]
    public void PlyExportIsBinaryWithNormalsAndColoursAndSaysTexturesWereDropped()
    {
        MeshExport export = new PlyExporter().Export(Sample(), "m");

        byte[] data = export.Files.Single().Data;
        string header = Encoding.ASCII.GetString(data, 0, Encoding.ASCII.GetString(data).IndexOf("end_header\n", StringComparison.Ordinal) + 11);
        Assert.Contains("format binary_little_endian 1.0", header);
        Assert.Contains("element vertex 7", header);
        Assert.Contains("property float nx", header);
        Assert.Contains("property uchar red", header);
        Assert.Contains("element face 3", header);
        Assert.Equal(header.Length + 7 * (12 + 12 + 3) + 3 * 13, data.Length);
        Assert.Contains(export.Notes, n => n.StartsWith("Textures were dropped"));
    }

    [Fact]
    public void StlExportHasOneRecordPerTriangleWithAFacetNormal()
    {
        MeshExport export = new StlExporter().Export(Sample(), "m");

        byte[] data = export.Files.Single().Data;
        Assert.Equal(84 + 3 * 50, data.Length);
        Assert.Equal(3u, BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(80)));
        Assert.Equal(1f, BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(84 + 8)), 4);
        Assert.Contains(export.Notes, n => n.Contains("geometry only"));
    }

    [Fact]
    public void ASourceThatMovedExportsStaticGeometryAndSaysSoForEveryStaticFormat()
    {
        MeshDocument moving = Sample(hadMotion: true);

        foreach (IMeshExporter exporter in MeshExporters.All)
            Assert.Contains(exporter.Export(moving, "m").Notes, n => n.StartsWith("Static geometry only"));
    }

    [Fact]
    public void TheRegistryFindsAFormatByIdAndNamesTheSupportedOnesForAnUnknownId()
    {
        Assert.Equal(["obj", "ply", "stl", "glb"], MeshExporters.All.Select(e => e.Id));
        Assert.Equal("stl", MeshExporters.Get("STL").Id);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MeshExporters.Get("fbx"));

        Assert.Contains("obj, ply, stl, glb", error.Message);
    }

    [Fact]
    public void AnObjKeepsNormalsOnlyWhenEveryCornerHasOneAndIgnoresInlineComments()
    {
        MeshDocument partial = ObjDocumentReader.Parse("v 0 0 0 # first\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2 3 # a face\n");
        MeshDocument full = ObjDocumentReader.Parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n");

        Assert.Null(partial.Primitives.Single().Geometry.Normals);
        Assert.Contains(partial.Notes, n => n.Contains("normals were dropped"));
        Assert.Equal(1, partial.TriangleCount);
        Assert.NotNull(full.Primitives.Single().Geometry.Normals);
    }

    [Fact]
    public void ObjExportKeepsMaterialNamesUniqueAndWritesBothNormalMapKeywords()
    {
        MeshDocument source = Sample();
        MeshDocument renamed = new()
        {
            Primitives = source.Primitives,
            Materials = [source.Materials[0] with { Name = "Skin & Bone" }, source.Materials[1] with { Name = "Skin & Bone" }],
        };

        MeshExport export = new ObjExporter().Export(renamed, "m");

        string mtl = Encoding.UTF8.GetString(export.Files[1].Data);
        Assert.Contains("newmtl Skin___Bone\n", mtl);
        Assert.Contains("newmtl Skin___Bone_1\n", mtl);
        Assert.Contains("norm m_0_normal.png", mtl);
        Assert.Contains("map_Bump m_0_normal.png", mtl);
        Assert.Equal("model/obj", export.Files[0].ContentType);
    }

    [Fact]
    public void MaterialNamesStayUniqueWhenASuffixedNameIsAlreadyTaken()
    {
        MeshDocument source = Sample();
        MeshMaterial plain = new();
        MeshDocument three = new()
        {
            Primitives = [source.Primitives[0]],
            Materials = [plain with { Name = "x" }, plain with { Name = "x_2" }, plain with { Name = "x" }],
        };

        string mtl = Encoding.UTF8.GetString(new ObjExporter().Export(three, "m").Files[1].Data);

        string[] names = [.. mtl.Split('\n').Where(l => l.StartsWith("newmtl ")).Select(l => l[7..])];
        Assert.Equal(3, names.Distinct().Count());
    }

    [Fact]
    public void ObjNormalsAreNormalisedAndAZeroOneDropsThemWithANote()
    {
        MeshDocument scaled = ObjDocumentReader.Parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 5\nf 1//1 2//1 3//1\n");
        MeshDocument zero = ObjDocumentReader.Parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nf 1//1 2//1 3//1\n");

        Assert.Equal([0f, 0f, 1f], scaled.Primitives.Single().Geometry.Normals!.Take(3));
        Assert.Null(zero.Primitives.Single().Geometry.Normals);
        Assert.Contains(zero.Notes, n => n.Contains("zero-length"));
    }

    [Fact]
    public void ObjRecordsItDoesNotReadAreNotedAndAMaskedMaterialIsNotWrittenAsTransparent()
    {
        MeshDocument document = ObjDocumentReader.Parse("v 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0\nl 1 2\nf 1 2 3\n");
        MeshDocument masked = new()
        {
            Primitives = [new MeshPrimitive { Geometry = document.Primitives[0].Geometry, Material = 0 }],
            Materials = [new MeshMaterial { BaseColorFactor = [1, 1, 1, 0.3f], AlphaMode = MeshAlphaMode.Mask }],
        };

        Assert.Contains(document.Notes, n => n.StartsWith("Vertex colours on v records"));
        Assert.Contains(document.Notes, n => n.StartsWith("Line and point records"));
        Assert.Contains("d 1\n", Encoding.UTF8.GetString(new ObjExporter().Export(masked, "m").Files[1].Data));
    }

    [Fact]
    public void AnAttributeThatDoesNotMatchThePositionsIsDroppedWithANoteNotSilently()
    {
        byte[] glb = RawGlb("", """{"attributes":{"POSITION":0,"TEXCOORD_0":0}}""");

        MeshDocument document = GlbReader.ParseDocument(glb);

        Assert.Null(document.Primitives.Single().Geometry.Uvs);
        Assert.Contains(document.Notes, n => n.StartsWith("UV coordinates (TEXCOORD_0) could not be read"));
    }

    [Fact]
    public void ADocumentFromAnObjWithoutNormalsExportsToGlbWithoutThem()
    {
        MeshDocument obj = ObjDocumentReader.Parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");

        MeshDocument glb = GlbReader.ParseDocument(new GlbExporter().Export(obj, "m").Files.Single().Data);

        Assert.Null(glb.Primitives.Single().Geometry.Normals);
        Assert.Equal(1, glb.TriangleCount);
    }
}
