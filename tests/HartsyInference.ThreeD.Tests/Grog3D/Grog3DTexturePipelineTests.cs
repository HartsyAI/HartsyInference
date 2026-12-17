using System.Numerics;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The parts of Grog3D texturing that need no weights: the options, the frames the baked mesh moves between, the GLB, and the refusals.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DTexturePipelineTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("grog3d-texture-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private static OVoxelGrid Grid(Vector3 origin, float side) => new([], [], [], Grog3DRelease.MeshResolution, origin, side);

    [Fact]
    public void TheOptions_DefaultToTheReleasesBake_AndRefuseWhatTheRunWouldTripOver()
    {
        Grog3DTextureOptions options = new();
        options.Validate();
        Assert.Equal(2048, options.TextureSize);
        Assert.Equal(400_000, options.BakeFaces);
        Assert.Equal(12, options.Sampler().Steps);
        Assert.Equal(3.0f, options.Sampler().GuidanceStrength);
        Assert.Equal(0.9, options.Sampler().IntervalHigh);
        Assert.Equal(4, (options with { Steps = 4 }).Sampler().Steps);

        Assert.Throws<ArgumentOutOfRangeException>(() => (options with { Steps = 0 }).Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => (options with { TextureSize = 8 }).Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => (options with { TextureSize = Grog3DTextureOptions.MaxTextureSize + 1 }).Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => (options with { BakeFaces = 10 }).Validate());
    }

    [Fact]
    public void TheUnitCube_AndTheScene_AreTheSameMeshInTwoFrames()
    {
        OVoxelGrid grid = Grid(new Vector3(-1.5f, 2f, 0.25f), 4f);
        Mesh scene = new() { Vertices = [-1.5f, 2f, 0.25f, 0.5f, 4f, 2.25f, 2.5f, 6f, 4.25f], Indices = [0, 1, 2], Normals = [0, 0, 1, 0, 0, 1, 0, 0, 1] };

        Mesh unit = Grog3DTexturePipeline.ToUnit(scene, grid);

        Assert.Equal([-0.5f, -0.5f, -0.5f, 0f, 0f, 0f, 0.5f, 0.5f, 0.5f], unit.Vertices);
        Mesh back = Grog3DTexturePipeline.FromUnit(new Mesh { Vertices = unit.Vertices, Indices = unit.Indices, Normals = scene.Normals, Uvs = [0, 0, 1, 0, 0, 1] }, grid);
        Assert.Equal(scene.Vertices, back.Vertices);
        Assert.Equal(scene.Indices, back.Indices);
        Assert.Equal(scene.Normals!, back.Normals!);
        Assert.Equal(new float[] { 0, 0, 1, 0, 0, 1 }, back.Uvs!);
    }

    [Fact]
    public void TheGlb_CarriesTheMaterial_AndTheUprightRootNode()
    {
        Mesh mesh = new() { Vertices = [0, 0, 0, 1, 0, 0, 0, 1, 0], Indices = [0, 1, 2], Normals = [0, 0, 1, 0, 0, 1, 0, 0, 1], Uvs = [0, 0, 1, 0, 0, 1] };
        PbrMaterial material = new()
        {
            BaseColor = new TextureImage(2, 2, 3, new byte[12]), Metallic = new TextureImage(2, 2, 1, new byte[4]), Roughness = new TextureImage(2, 2, 1, new byte[4]),
        };

        byte[] glb = new Grog3DTextureResult(mesh, material, 1, []).ToGlb();

        Assert.Equal("glTF", System.Text.Encoding.ASCII.GetString(glb, 0, 4));
        string json = System.Text.Encoding.UTF8.GetString(glb, 20, BitConverter.ToInt32(glb, 12));
        Assert.Contains("TEXCOORD_0", json);
        Assert.Contains("baseColorTexture", json);
        Assert.Contains("\"matrix\"", json);
    }

    [Fact]
    public void AFolderWithoutTheTextureFiles_IsRefused()
    {
        foreach (string name in new[]
        {
            Grog3DModelFiles.VggtFile, Grog3DModelFiles.StructureFlowFile, Grog3DModelFiles.GeometryFlowFile, Grog3DModelFiles.StructureDecoderFile,
            Grog3DModelFiles.ShapeDecoderFile, Path.Combine(Grog3DModelFiles.DinoFolder, "model.safetensors"),
        })
        {
            string path = Path.Combine(_root, name);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllBytes(path, []);
        }

        Grog3DModelFiles files = Grog3DModelFiles.Resolve(_root);
        using CpuBackend backend = new();

        HartsyInferenceException failure = Assert.Throws<HartsyInferenceException>(() => new Grog3DTexturePipeline(backend, files));
        Assert.Contains(Grog3DModelFiles.TextureFlowFile, failure.Message);
    }
}
