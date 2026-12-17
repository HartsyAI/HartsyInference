using HartsyInference.Core.Backends.Cpu;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>What the Grog3D pipeline refuses before it reads a weight, and the options it hands the samplers.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DPipelineTests
{
    private static Grog3DModelFiles NoFiles() => new()
    {
        Vggt = "missing.pt", StructureFlow = "missing.pt", GeometryFlow = "missing.pt", StructureDecoder = "missing.safetensors", ShapeDecoder = "missing.safetensors",
        Dino = "missing.safetensors",
    };

    private static Grog3DPhoto Photo(int width, int height) => new() { Rgb = new byte[width * height * 3], Width = width, Height = height };

    [Fact]
    public void NoPhotos_AreRefused_BeforeAnyWeightIsRead()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());
        Assert.Throws<ArgumentException>(() => pipeline.Reconstruct([]));
    }

    [Fact]
    public void PhotosOfDifferentSizes_AreRefused()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());
        ArgumentException refused = Assert.Throws<ArgumentException>(() => pipeline.Reconstruct([Photo(8, 6), Photo(6, 8)]));
        Assert.Contains("same size", refused.Message);
    }

    [Fact]
    public void APhotoWhoseBufferDoesNotFit_IsRefused()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());
        Assert.Throws<ArgumentException>(() => pipeline.Reconstruct([new Grog3DPhoto { Rgb = new byte[5], Width = 8, Height = 6 }]));
    }

    [Fact]
    public void TheDefaultOptions_AreTheReleasesSamplers()
    {
        Grog3DOptions options = new();
        Assert.Equal(12, options.StructureSampler().Steps);
        Assert.Equal(12, options.GeometrySampler().Steps);
        Assert.Equal(7.5f, options.StructureSampler().GuidanceStrength);
        Assert.Equal(0.5f, options.GeometrySampler().GuidanceRescale);
        Assert.Equal(1_000_000, options.TargetFaces);
        Assert.True(options.Repair);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(715_827_883)]
    [InlineData(int.MaxValue)]
    public void ATargetFaceCountTheRepairCannotTake_IsRefusedWithTheOptions_NotAfterTheRun(int faces)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Grog3DOptions { TargetFaces = faces }.Validate());
        new Grog3DOptions { TargetFaces = faces, Repair = false }.Validate();
    }

    [Theory]
    [InlineData(1)]
    [InlineData(715_827_882)]
    public void TheEdgesOfTheTargetFaceRange_Pass(int faces)
    {
        new Grog3DOptions { TargetFaces = faces }.Validate();
    }

    [Fact]
    public void AnOptionsObjectWithAZeroStepCount_IsRefusedBeforeAnyWeightIsRead()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());

        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Reconstruct([Photo(8, 6)], new Grog3DOptions { StructureSteps = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Reconstruct([Photo(8, 6)], new Grog3DOptions { TargetFaces = 0 }));
    }

    [Fact]
    public void TheSceneMesh_KeepsItsNormals_AndMovesAndScalesItsVertices()
    {
        Mesh decoded = new() { Vertices = [-0.5f, 0f, 0.5f, 0f, 0.5f, 0f, 0.5f, 0f, 0f], Indices = [0, 1, 2], Normals = [0f, 0f, 1f, 0f, 1f, 0f, 1f, 0f, 0f] };

        Mesh scene = Grog3DPipeline.ToScene(decoded, new PaddedCube(10f, 20f, 30f, 4f));

        Assert.Equal([10f, 22f, 34f, 12f, 24f, 32f, 14f, 22f, 32f], scene.Vertices);
        Assert.Equal(decoded.Normals, scene.Normals);
        Assert.Equal(decoded.Indices, scene.Indices);
    }

    [Fact]
    public void AStepOverride_ChangesOnlyTheSteps()
    {
        Grog3DOptions options = new() { StructureSteps = 3, GeometrySteps = 5 };
        Assert.Equal(3, options.StructureSampler().Steps);
        Assert.Equal(5, options.GeometrySampler().Steps);
        Assert.Equal(Grog3DRelease.StructureSampler.RescaleT, options.StructureSampler().RescaleT);
        Assert.Throws<ArgumentOutOfRangeException>(() => new Grog3DOptions { GeometrySteps = 0 }.GeometrySampler());
    }
}
