using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The Grog3D file resolver and the one-stage-at-a-time weight plan, on temporary folders of empty or sized files; the real install is checked when
/// <c>GROG3D_VGGT</c> names its VGGT-Omega file.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DModelFilesTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("grog3d-files-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string Touch(string relative, int bytes = 0)
    {
        string path = Path.Combine(_root, relative);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, new byte[bytes]);
        return path;
    }

    private string MakeInstall(string folder, bool texture)
    {
        foreach (string name in new[]
        {
            Grog3DModelFiles.VggtFile, Grog3DModelFiles.StructureFlowFile, Grog3DModelFiles.GeometryFlowFile, Grog3DModelFiles.StructureDecoderFile,
            Grog3DModelFiles.ShapeDecoderFile, Path.Combine(Grog3DModelFiles.DinoFolder, "model.safetensors"),
        })
        {
            Touch(Path.Combine(folder, name));
        }

        if (texture)
        {
            Touch(Path.Combine(folder, Grog3DModelFiles.TextureFlowFile));
            Touch(Path.Combine(folder, Grog3DModelFiles.TextureDecoderFile));
            Touch(Path.Combine(folder, Grog3DModelFiles.ShapeEncoderFile));
        }

        return Path.Combine(_root, folder);
    }

    [Fact]
    public void AFolderWithEveryFile_Resolves_AndATextureIsOptional()
    {
        string dir = MakeInstall("grog3d", texture: false);

        Grog3DModelFiles files = Grog3DModelFiles.Resolve(dir);

        Assert.EndsWith(Grog3DModelFiles.VggtFile, files.Vggt);
        Assert.EndsWith(Grog3DModelFiles.GeometryFlowFile, files.GeometryFlow);
        Assert.EndsWith("model.safetensors", files.Dino);
        Assert.Null(files.TextureFlow);
        Assert.False(files.HasTexture);
        Assert.True(Grog3DModelFiles.Resolve(MakeInstall("grog3d-tex", texture: true)).HasTexture);
    }

    [Fact]
    public void AFileInsideTheFolder_ResolvesTheFolder()
    {
        string dir = MakeInstall("grog3d", texture: false);

        Grog3DModelFiles files = Grog3DModelFiles.Resolve(Path.Combine(dir, Grog3DModelFiles.VggtFile));

        Assert.Equal(Path.Combine(dir, Grog3DModelFiles.StructureFlowFile), files.StructureFlow);
    }

    [Fact]
    public void TheDecodersAndDinov3_CanSitWhereTrellis2KeepsThem()
    {
        string dir = Path.Combine(_root, "3D", "grog3d");
        foreach (string name in new[] { Grog3DModelFiles.VggtFile, Grog3DModelFiles.StructureFlowFile, Grog3DModelFiles.GeometryFlowFile, Grog3DModelFiles.StructureDecoderFile })
        {
            Touch(Path.Combine("3D", "grog3d", name));
        }

        string shape = Touch(Path.Combine("3D", "TRELLIS2-ShapeVAE", Grog3DModelFiles.ShapeDecoderFile));
        string dino = Touch(Path.Combine("DINOv3", "model.safetensors"));

        Grog3DModelFiles files = Grog3DModelFiles.Resolve(dir);

        Assert.Equal(shape, files.ShapeDecoder);
        Assert.Equal(dino, files.Dino);
    }

    [Fact]
    public void MissingFiles_AreNamedWithThePlacesSearched()
    {
        string dir = Path.Combine(_root, "grog3d");
        Touch(Path.Combine("grog3d", Grog3DModelFiles.VggtFile));

        FileNotFoundException error = Assert.Throws<FileNotFoundException>(() => Grog3DModelFiles.Resolve(dir));

        Assert.Contains(Grog3DModelFiles.StructureFlowFile, error.Message);
        Assert.Contains(Grog3DModelFiles.GeometryFlowFile, error.Message);
        Assert.Contains("DINOv3", error.Message);
        Assert.Contains("looked in", error.Message);
        Assert.DoesNotContain(Grog3DModelFiles.VggtFile, error.Message);
        Assert.Throws<DirectoryNotFoundException>(() => Grog3DModelFiles.Resolve(Path.Combine(_root, "nowhere")));
    }

    [Fact]
    public void TheFlows_HaveTheParameterCountOfTheRelease()
    {
        long structure = Grog3DMemoryPlan.FlowParameters(Grog3DRelease.StructureFlow);
        long geometry = Grog3DMemoryPlan.FlowParameters(Grog3DRelease.GeometryFlow);

        output.WriteLine($"structure flow {structure:N0} parameters, geometry flow {geometry:N0}");
        // The dossier counts 1.350 B for each (the file size over four bytes, the structure flow's rope buffer not a parameter).
        Assert.InRange(structure, 1_330_000_000L, 1_370_000_000L);
        Assert.InRange(geometry, 1_330_000_000L, 1_370_000_000L);
        Assert.NotEqual(structure, geometry);
    }

    [Fact]
    public void ThePlan_ListsTheStagesInRunOrder_AndSizesThemFromTheirFiles()
    {
        string dir = MakeInstall("grog3d", texture: false);
        Grog3DModelFiles files = Grog3DModelFiles.Resolve(dir);
        File.WriteAllBytes(files.Vggt, new byte[4000]);
        File.WriteAllBytes(files.ShapeDecoder, new byte[600]);

        IReadOnlyList<Grog3DStageMemory> stages = Grog3DMemoryPlan.Stages(files);

        Assert.Equal(
            [Grog3DMemoryPlan.Vggt, Grog3DMemoryPlan.Dino, Grog3DMemoryPlan.StructureFlow, Grog3DMemoryPlan.StructureDecoder, Grog3DMemoryPlan.GeometryFlow, Grog3DMemoryPlan.ShapeDecoder],
            stages.Select(s => s.Stage));
        Assert.Equal(1000, stages[0].Parameters);
        Assert.Equal(300, stages[5].Parameters);
        Assert.Equal(4000, stages[0].Bytes(DType.F32));
        Assert.Equal(2000, stages[0].Bytes(DType.BF16));
        Assert.Equal(2000, stages[0].Bytes(DType.F16));
        Assert.Throws<ArgumentOutOfRangeException>(() => stages[0].Bytes(DType.Q4_0));
    }

    [Fact]
    public void OneStageAtATime_NeedsTheLargestStageNotTheSum_AndFitsIsCheckedAgainstTheDevice()
    {
        IReadOnlyList<Grog3DStageMemory> stages = [new("a", 100), new("b", 300), new("c", 200)];

        Assert.Equal(1200, Grog3DMemoryPlan.TotalWeightBytes(stages, DType.BF16));
        Assert.Equal(600, Grog3DMemoryPlan.PeakWeightBytes(stages, DType.BF16));
        Assert.Equal(1200, Grog3DMemoryPlan.PeakWeightBytes(stages, DType.F32));
        Assert.True(Grog3DMemoryPlan.Fits(stages, DType.BF16, activationBytes: 400, deviceBytes: 1000));
        Assert.False(Grog3DMemoryPlan.Fits(stages, DType.BF16, activationBytes: 401, deviceBytes: 1000));
        Assert.False(Grog3DMemoryPlan.Fits(stages, DType.F32, activationBytes: 0, deviceBytes: 1000));
    }

    [Fact]
    public void TheTable_NamesEveryStage_AndBothTotals()
    {
        IReadOnlyList<Grog3DStageMemory> stages = [new(Grog3DMemoryPlan.Vggt, 1_144_000_000), new(Grog3DMemoryPlan.StructureFlow, 1_350_000_000)];

        string table = Grog3DMemoryPlan.Describe(stages);

        output.WriteLine(table);
        Assert.Contains(Grog3DMemoryPlan.Vggt, table);
        Assert.Contains(Grog3DMemoryPlan.StructureFlow, table);
        Assert.Contains("all resident", table);
        Assert.Contains("one at a time", table);
    }

    [RealWeightsFact("GROG3D_VGGT")]
    public void TheRealInstall_Resolves_AndTheTableIsPrinted()
    {
        Grog3DModelFiles files = Grog3DModelFiles.Resolve(Environment.GetEnvironmentVariable("GROG3D_VGGT")!);

        IReadOnlyList<Grog3DStageMemory> stages = Grog3DMemoryPlan.Stages(files);

        output.WriteLine(Grog3DMemoryPlan.Describe(stages));
        Assert.InRange(stages[0].Parameters, 1_100_000_000L, 1_200_000_000L);
        Assert.InRange(Grog3DMemoryPlan.PeakWeightBytes(stages, DType.BF16), 2_000_000_000L, 3_000_000_000L);
    }
}
